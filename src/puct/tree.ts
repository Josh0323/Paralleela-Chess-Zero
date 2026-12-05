import { compareMoveIds, type MoveId } from '../chess/move.js';
import type { ChessState } from '../chess/state.js';
import type { Evaluator, Search, Wdl } from '../engine/contract.js';
import { readEvaluations, terminalValue, type LeafEvaluation } from '../engine/evaluation.js';
import { treeSearch, type RootSummary, type SearchTree } from '../engine/search.js';
import { assertExploration, explorationCoefficient, type ExplorationSchedule } from './exploration.js';

interface PuctOptions {
  readonly exploration: ExplorationSchedule;
  /** Q of an unvisited edge, for the player choosing it; 0 reproduces AlphaGo Zero */
  readonly unvisitedValue: number;
  readonly batchSize: number;
  readonly nodes: number;
}

// visits and totalValue count completed backups, from the perspective of the player choosing the edge
interface Edge {
  readonly move: MoveId;
  readonly prior: number;
  visits: number;
  totalValue: number;
  child: Node | null;
}

// A node exists once it is expanded or known to be terminal; transpositions stay separate nodes
interface Expanded {
  readonly kind: 'expanded';
  readonly state: ChessState;
  readonly wdl: Wdl;
  /** In legalMoveIds() order */
  readonly edges: readonly Edge[];
}

interface Terminal {
  readonly kind: 'terminal';
  readonly state: ChessState;
  readonly value: number;
}

type Node = Expanded | Terminal;

interface Walk {
  readonly nodes: readonly Expanded[];
  readonly edges: readonly Edge[];
}

// params.batchSize 1 (the default) is serial PUCT; larger batches add virtual loss and send up to batchSize leaves per evaluator call
export const puctSearch: Search = treeSearch((root, params, evaluator) => {
  const batchSize = params.batchSize ?? 1;
  if (!Number.isSafeInteger(batchSize) || batchSize < 1) throw new Error(`batchSize must be a safe integer ≥ 1, received ${String(batchSize)}`);
  return PuctTree.create(root, evaluator, { exploration: params.exploration, unvisitedValue: params.unvisitedValue, batchSize, nodes: params.nodes });
});

// The root evaluation is not a simulation, so Σ N(root, ·) = nodes
class PuctTree implements SearchTree {
  readonly #root: Expanded;
  readonly #evaluator: Evaluator;
  readonly #options: PuctOptions;
  #simulations = 0;

  private constructor(root: Expanded, evaluator: Evaluator, options: PuctOptions) {
    this.#root = root;
    this.#evaluator = evaluator;
    this.#options = options;
  }

  static async create(root: ChessState, evaluator: Evaluator, options: PuctOptions): Promise<PuctTree> {
    assertExploration(options.exploration);
    if (!(Math.abs(options.unvisitedValue) <= 1)) throw new Error(`unvisitedValue must lie in [-1, 1], received ${options.unvisitedValue}`);
    const [evaluation] = await readEvaluations([root], evaluator);
    return new PuctTree(expand(root, evaluation!), evaluator, options);
  }

  get nodes(): number {
    return this.#simulations;
  }

  get done(): boolean {
    return this.#simulations >= this.#options.nodes;
  }

  // Walks that end at a terminal commit at once; the others are evaluated in one call and commit together,
  // so a failed evaluation commits none of them; a walk that reaches a leaf already in the batch ends gathering
  async step(): Promise<void> {
    const size = Math.min(this.#options.batchSize, this.#options.nodes - this.#simulations);
    const virtual = new Map<Edge, number>();
    const pending: { walk: Walk; state: ChessState }[] = [];
    let terminals = 0;
    while (pending.length + terminals < size) {
      const walk = this.#walk(virtual);
      const leaf = walk.edges.at(-1)!;
      if (leaf.child?.kind === 'terminal') {
        this.#backup(walk, leaf.child.state, leaf.child.value);
        terminals++;
        continue;
      }
      if (virtual.has(leaf)) break;
      const state = walk.nodes.at(-1)!.state.play(leaf.move);
      const status = state.status();
      if (status.kind !== 'ongoing') {
        leaf.child = { kind: 'terminal', state, value: terminalValue(status) };
        this.#backup(walk, state, leaf.child.value);
        terminals++;
        continue;
      }
      pending.push({ walk, state });
      for (const edge of walk.edges) virtual.set(edge, (virtual.get(edge) ?? 0) + 1);
    }
    if (pending.length === 0) return;
    const evaluations = await readEvaluations(pending.map((p) => p.state), this.#evaluator);
    pending.forEach(({ walk, state }, i) => {
      walk.edges.at(-1)!.child = expand(state, evaluations[i]!);
      this.#backup(walk, state, evaluations[i]!.value);
    });
  }

  root(): RootSummary {
    return {
      wdl: this.#root.wdl,
      children: this.#root.edges.map((e) => ({ move: e.move, visits: e.visits, q: e.visits > 0 ? e.totalValue / e.visits : null, prior: e.prior })),
    };
  }

  #walk(virtual: ReadonlyMap<Edge, number>): Walk {
    const nodes: Expanded[] = [];
    const edges: Edge[] = [];
    let node = this.#root;
    for (;;) {
      const edge = this.#select(node, virtual);
      nodes.push(node);
      edges.push(edge);
      if (edge.child === null || edge.child.kind === 'terminal') return { nodes, edges };
      node = edge.child;
    }
  }

  // score = Q + C(n) · P · √n / (1 + N), with n = Σ N; each pending walk through an edge counts as a visit worth −1
  // Ties go to the larger prior, then the smaller MoveId
  #select(node: Expanded, virtual: ReadonlyMap<Edge, number>): Edge {
    let parentVisits = 0;
    for (const edge of node.edges) parentVisits += edge.visits + (virtual.get(edge) ?? 0);
    const coefficient = explorationCoefficient(this.#options.exploration, parentVisits);
    const sqrtParent = Math.sqrt(parentVisits);
    let best = node.edges[0]!;
    let bestScore = -Infinity;
    for (const edge of node.edges) {
      const losses = virtual.get(edge) ?? 0;
      const visits = edge.visits + losses;
      const q = visits === 0 ? this.#options.unvisitedValue : (edge.totalValue - losses) / visits;
      const score = q + coefficient * ((edge.prior * sqrtParent) / (1 + visits));
      const better = score !== bestScore ? score > bestScore : edge.prior !== best.prior ? edge.prior > best.prior : compareMoveIds(edge.move, best.move) < 0;
      if (better) {
        best = edge;
        bestScore = score;
      }
    }
    return best;
  }

  // value is for the leaf's side to move, so the edge just above the leaf gets −value; a draw adds +0, never −0
  #backup(walk: Walk, leaf: ChessState, value: number): void {
    walk.edges.forEach((edge, t) => {
      edge.visits += 1;
      edge.totalValue += value === 0 ? 0 : walk.nodes[t]!.state.sideToMove === leaf.sideToMove ? value : -value;
    });
    this.#simulations++;
  }
}

function expand(state: ChessState, evaluation: LeafEvaluation): Expanded {
  const edges = state.legalMoveIds().map((move, i): Edge => ({ move, prior: evaluation.priors[i]!, visits: 0, totalValue: 0, child: null }));
  return { kind: 'expanded', state, wdl: evaluation.wdl, edges };
}
