// PMCTS v4 Algorithm 2 on the CPU in float64: the reference GpuPmcts must match, and the CPU fallback
// Each iteration samples N particle paths from every node's quantized proposal, expands the new leaves with one evaluator call,
// reweights and deduplicates the particles, and updates every node on a surviving path with Eq. 9
// Nothing changes until the evaluator has returned, so a failed evaluation leaves the search unchanged

import { compareMoveIds, type MoveId } from '../chess/move.js';
import type { ChessState } from '../chess/state.js';
import type { Color } from '../chess/types.js';
import type { Evaluator } from '../engine/contract.js';
import { readEvaluations, terminalValue } from '../engine/evaluation.js';
import { hash32 } from '../engine/rng.js';
import { deduplicate, nodeBackups, updatedStatistics } from './backup.js';
import { PMCTS_ETA, PMCTS_MAX_DEPTH } from './config.js';
import { nodePolicy, type ChildStats } from './policy.js';
import { assertCounterRange, drawU, quantizeProposal, sampleEdge } from './thresholds.js';

export interface ParticleMctsOptions {
  readonly particles: number;
  readonly iterations: number;
  /** u32; the RNG key is hash32(seed) */
  readonly seed: number;
  readonly maxDepth?: number;
}

export interface PmctsNodeView {
  readonly index: number;
  readonly parent: number;
  readonly action: MoveId | null;
  readonly kind: 'expanded' | 'terminal';
  readonly rawValue: number;
  readonly v: number;
  readonly M: number;
  readonly children: readonly number[];
}

export interface PmctsRootChild {
  readonly move: MoveId;
  readonly prior: number;
  readonly visits: number;
  /** From the root's side to move, null when unvisited */
  readonly q: number | null;
  /** π_search, Eq. 50 */
  readonly searchPolicy: number;
  /** π̄, Eq. 51: π_search restricted to visited moves */
  readonly visitedPolicy: number;
}

export interface PmctsRootOutput {
  /** argmax π̄; ties to larger M, then smaller MoveId */
  readonly move: MoveId;
  /** Σ π̄ q, Eq. 50 */
  readonly value: number;
  readonly children: readonly PmctsRootChild[];
}

interface PmctsNode {
  readonly index: number;
  readonly state: ChessState;
  readonly kind: 'expanded' | 'terminal';
  readonly parent: PmctsNode | null;
  readonly parentEdge: number;
  /** The evaluator's w − l, or the exact value of a terminal node, for the side to move */
  readonly rawValue: number;
  readonly actions: readonly MoveId[];
  readonly priors: readonly number[];
  /** Slots number every edge in node allocation order; equal final slots mean equal paths */
  readonly edgeStart: number;
  readonly children: (PmctsNode | null)[];
  /** Running mean of returns and its weight, Eq. 9 */
  v: number;
  M: number;
  /** What the next selection samples: the target and the quantized proposal with its thresholds */
  snapshot: { readonly logTarget: readonly number[]; readonly logQuantized: readonly number[]; readonly thresholds: Uint32Array } | null;
}

interface Walk {
  readonly particle: number;
  readonly nodes: readonly PmctsNode[];
  readonly finalSlot: number;
  readonly terminal: boolean;
  /** Σ log π_i − log q̂_i along the path, Eq. 7 */
  readonly logWeight: number;
}

function perspective(value: number, from: Color, to: Color): number {
  if (value === 0) return 0;
  return from === to ? value : -value;
}

export class ParticleMcts {
  readonly #evaluator: Evaluator;
  readonly #particles: number;
  readonly #iterations: number;
  readonly #maxDepth: number;
  readonly #key: number;
  readonly #nodes: PmctsNode[] = [];
  #edgeCount = 0;
  #iteration = 0;

  private constructor(evaluator: Evaluator, particles: number, iterations: number, maxDepth: number, key: number) {
    this.#evaluator = evaluator;
    this.#particles = particles;
    this.#iterations = iterations;
    this.#maxDepth = maxDepth;
    this.#key = key;
  }

  static async create(root: ChessState, evaluator: Evaluator, options: ParticleMctsOptions): Promise<ParticleMcts> {
    const { particles, iterations, seed, maxDepth = PMCTS_MAX_DEPTH } = options;
    for (const [name, value] of [['particles', particles], ['iterations', iterations], ['maxDepth', maxDepth]] as const) {
      if (!Number.isSafeInteger(value) || value < 1) throw new Error(`${name} must be a safe integer ≥ 1, received ${String(value)}`);
    }
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) throw new Error(`seed must be a u32, received ${String(seed)}`);
    assertCounterRange(iterations - 1, particles, maxDepth);
    if (root.status().kind !== 'ongoing') throw new Error(`Cannot search a finished game (${root.fen()})`);
    const search = new ParticleMcts(evaluator, particles, iterations, maxDepth, hash32(seed >>> 0));
    const [evaluation] = await readEvaluations([root], evaluator);
    search.#refresh(search.#append(root, null, -1, 'expanded', evaluation!.value, evaluation!.priors));
    return search;
  }

  async runIteration(): Promise<void> {
    if (this.#iteration >= this.#iterations) throw new Error(`All ${this.#iterations} iterations have run`);
    const walks = this.#select();

    const leafSlots = [...new Set(walks.filter((w) => !w.terminal).map((w) => w.finalSlot))].sort((a, b) => a - b);
    const pending = leafSlots.map((slot) => {
      const parent = walks.find((w) => w.finalSlot === slot)!.nodes.at(-1)!;
      const edge = slot - parent.edgeStart;
      const state = parent.state.play(parent.actions[edge]!);
      return { slot, parent, edge, state, status: state.status() };
    });
    const toEvaluate = pending.filter((p) => p.status.kind === 'ongoing');
    const evaluations = toEvaluate.length > 0 ? await readEvaluations(toEvaluate.map((p) => p.state), this.#evaluator) : [];
    const evaluationOf = new Map(toEvaluate.map((p, k) => [p.slot, evaluations[k]!]));
    const created = pending.map((p) => {
      const evaluation = evaluationOf.get(p.slot);
      return evaluation === undefined
        ? this.#append(p.state, p.parent, p.edge, 'terminal', terminalValue(p.status), [])
        : this.#append(p.state, p.parent, p.edge, 'expanded', evaluation.value, evaluation.priors);
    });

    // Retrospective reweighting: a particle that created a leaf takes π_{i+1}/π_i of its last edge, on post-expansion statistics
    const newSlots = new Set(leafSlots);
    const after = new Map<PmctsNode, readonly number[]>();
    for (const p of pending) if (!after.has(p.parent)) after.set(p.parent, this.#policyOf(p.parent).logTarget);
    const survivors = deduplicate(
      walks.map((walk) => {
        let logWeight = walk.logWeight;
        if (newSlots.has(walk.finalSlot)) {
          const parent = walk.nodes.at(-1)!;
          const edge = walk.finalSlot - parent.edgeStart;
          logWeight = logWeight + after.get(parent)![edge]! - parent.snapshot!.logTarget[edge]!;
        }
        return { particle: walk.particle, finalSlot: walk.finalSlot, logWeight };
      }),
    );

    // A path to a new leaf backs up to its parent; a path to an existing terminal also includes the terminal, with its exact value
    const trajectories = survivors.map((s) => {
      const walk = walks[s.particle]!;
      const parent = walk.nodes.at(-1)!;
      const leaf = parent.children[s.finalSlot - parent.edgeStart]!;
      const nodes = walk.nodes.map((n) => n.index);
      const returns = walk.nodes.map((n) => perspective(leaf.rawValue, leaf.state.sideToMove, n.state.sideToMove));
      if (walk.terminal) {
        nodes.push(leaf.index);
        returns.push(leaf.rawValue);
      }
      return { logWeight: s.logWeight, nodes, returns };
    });

    const backups = nodeBackups(trajectories);
    for (const b of backups) {
      const node = this.#nodes[b.node]!;
      const next = updatedStatistics(node.v, node.M, b);
      if (node.kind === 'expanded') node.v = next.v;
      node.M = next.M;
    }
    for (const b of backups) if (this.#nodes[b.node]!.kind === 'expanded') this.#refresh(this.#nodes[b.node]!);
    for (const node of created) if (node.kind === 'expanded') this.#refresh(node);
    this.#iteration++;
  }

  // Draw t of particle n uses counter (i·N + n)·D + t, so the GPU samples the same paths
  #select(): Walk[] {
    const i = this.#iteration;
    const N = this.#particles;
    const D = this.#maxDepth;
    return Array.from({ length: N }, (_, n): Walk => {
      const nodes: PmctsNode[] = [];
      let node = this.#nodes[0]!;
      let logWeight = 0;
      for (let t = 0; ; t++) {
        if (t >= D) throw new Error(`Particle ${n} needs more than maxDepth = ${D} steps`);
        const snapshot = node.snapshot!;
        const edge = sampleEdge(snapshot.thresholds, 0, node.actions.length, drawU(this.#key, (i * N + n) * D + t));
        logWeight += snapshot.logTarget[edge]! - snapshot.logQuantized[edge]!;
        nodes.push(node);
        const child = node.children[edge]!;
        if (child === null || child.kind === 'terminal') {
          return { particle: n, nodes, finalSlot: node.edgeStart + edge, terminal: child !== null, logWeight };
        }
        node = child;
      }
    });
  }

  #append(state: ChessState, parent: PmctsNode | null, parentEdge: number, kind: 'expanded' | 'terminal', rawValue: number, priors: readonly number[]): PmctsNode {
    const actions = kind === 'expanded' ? state.legalMoveIds() : [];
    const node: PmctsNode = {
      index: this.#nodes.length,
      state,
      kind,
      parent,
      parentEdge,
      rawValue,
      actions,
      priors,
      edgeStart: this.#edgeCount,
      children: new Array<PmctsNode | null>(actions.length).fill(null),
      v: rawValue,
      M: 1,
      snapshot: null,
    };
    this.#edgeCount += actions.length;
    this.#nodes.push(node);
    if (parent !== null) parent.children[parentEdge] = node;
    return node;
  }

  #childStats(node: PmctsNode): (ChildStats | null)[] {
    return node.children.map((c) => (c === null ? null : { q: perspective(c.v, c.state.sideToMove, node.state.sideToMove), visits: c.M }));
  }

  #policyOf(node: PmctsNode) {
    return nodePolicy({ priors: node.priors, rawValue: node.rawValue, children: this.#childStats(node), eta: PMCTS_ETA });
  }

  #refresh(node: PmctsNode): void {
    const { logTarget, logProposal } = this.#policyOf(node);
    const { thresholds, logQuantized } = quantizeProposal(logTarget, logProposal);
    node.snapshot = { logTarget, logQuantized, thresholds };
  }

  rootOutput(): PmctsRootOutput {
    const root = this.#nodes[0]!;
    return pmctsRootOutput(root.actions, root.priors, root.rawValue, root.v, this.#childStats(root));
  }

  /** Every node in allocation order */
  describe(): readonly PmctsNodeView[] {
    return this.#nodes.map((n) => ({
      index: n.index,
      parent: n.parent === null ? -1 : n.parent.index,
      action: n.parent === null ? null : n.parent.actions[n.parentEdge]!,
      kind: n.kind,
      rawValue: n.rawValue,
      v: n.v,
      M: n.M,
      children: n.children.map((c) => (c === null ? -1 : c.index)),
    }));
  }
}

// Eqs. 50–51 at the root: π_search, π̄ restricted to visited moves, the move argmax π̄ and the value Σ π̄ q
// Before any visit π̄ has no support, so the highest prior plays
export function pmctsRootOutput(moves: readonly MoveId[], priors: readonly number[], rawValue: number, v: number, children: readonly (ChildStats | null)[]): PmctsRootOutput {
  const searchPolicy = nodePolicy({ priors, rawValue, children, eta: PMCTS_ETA }).logTarget.map((l) => Math.exp(l));
  const visitedMass = children.reduce((sum, c, a) => (c === null ? sum : sum + searchPolicy[a]!), 0);
  const rows: PmctsRootChild[] = moves.map((move, a) => {
    const c = children[a]!;
    return {
      move,
      prior: priors[a]!,
      visits: c === null ? 0 : c.visits,
      q: c === null ? null : c.q,
      searchPolicy: searchPolicy[a]!,
      visitedPolicy: c === null || visitedMass === 0 ? 0 : searchPolicy[a]! / visitedMass,
    };
  });
  const visited = rows.filter((c) => c.visits > 0);
  if (visited.length === 0) {
    const best = [...rows].sort((x, y) => y.prior - x.prior || compareMoveIds(x.move, y.move))[0]!;
    return { move: best.move, value: v, children: rows };
  }
  const best = [...visited].sort((x, y) => y.visitedPolicy - x.visitedPolicy || y.visits - x.visits || compareMoveIds(x.move, y.move))[0]!;
  return { move: best.move, value: visited.reduce((sum, c) => sum + c.visitedPolicy * c.q!, 0), children: rows };
}
