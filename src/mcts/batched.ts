/**
 * Batched PUCT with virtual loss: one evaluator call per batch of up to batchSize leaves
 *
 * Each walk adds a virtual loss (Stage 1 applyVirtualLoss) to every edge on its path, so later walks in the batch diverge
 * Virtual losses live in a per-batch map and never enter the tree's statistics
 * Terminal leaves are backed up as soon as a walk reaches them; a walk that reaches a leaf already in the batch ends gathering
 * With batchSize 1 no virtual loss is ever active during selection, so the search matches SerialMcts exactly
 */

import type { MoveId } from '../chess/move.js';
import { ChessState, type GameStatus } from '../chess/state.js';
import type { Evaluator, Wdl } from '../engine/contract.js';
import { applyVirtualLoss, type EdgeStats } from '../search/edge.js';
import { assertUnitValue } from '../search/errors.js';
import { assertExplorationSchedule } from '../search/exploration.js';
import { selectPuctAction, type PuctOptions } from '../search/select.js';
import { backupPath, type PerspectiveValue } from '../search/value.js';
import { MctsError } from './errors.js';
import { readEvaluations } from './evaluation.js';
import { expandedNode, frozenCopy, prepareNode, terminalNode, type ExpandedNode, type SearchNode, type TreeEdge } from './node.js';
import {
  describe as describeNode,
  greedyAction as greedyRootAction,
  rootStatistics as rootEdgeStatistics,
  visitDistribution as rootVisitDistribution,
  type RootEdgeStatistics,
  type TreeView,
} from './report.js';
import type { TreeAccess } from './serial.js';

export interface BatchedMctsOptions {
  readonly puct: PuctOptions;
  /** Most simulations per batch, and so most states per evaluator call */
  readonly batchSize: number;
}

export interface BatchTrace {
  /** Simulations committed by the batch, terminal ones included */
  readonly simulations: number;
  /** States sent to the evaluator in the batch's single call; 0 means no call was made */
  readonly evaluated: number;
  /** Gathering stopped early because a walk reached a leaf already in the batch */
  readonly collided: boolean;
}

interface Walk {
  readonly nodes: readonly ExpandedNode[];
  readonly edges: readonly TreeEdge[];
}

let readTree: (search: BatchedMcts) => TreeAccess;

export class BatchedMcts {
  static {
    readTree = (search) => Object.freeze({ root: frozenCopy(search.#root), simulations: search.#simulations });
  }

  readonly rootState: ChessState;
  readonly #root: SearchNode;
  readonly #evaluator: Evaluator;
  readonly #options: BatchedMctsOptions;
  #simulations = 0;
  #pending = false;

  private constructor(root: SearchNode, evaluator: Evaluator, options: BatchedMctsOptions) {
    this.rootState = root.state;
    this.#root = root;
    this.#evaluator = evaluator;
    this.#options = options;
  }

  /**
   * Creates a search and evaluates its root in a batch of one
   *
   * @throws MctsError with code 'invalid-options' for a bad root, evaluator, options or batchSize
   */
  static async create(root: ChessState, evaluator: Evaluator, options: BatchedMctsOptions): Promise<BatchedMcts> {
    if (!(root instanceof ChessState)) throw new MctsError('invalid-options', 'The search root must be a ChessState');
    if (typeof evaluator !== 'object' || evaluator === null || typeof evaluator.evaluate !== 'function') {
      throw new MctsError('invalid-options', 'The evaluator must be an object with an evaluate method');
    }
    if (typeof options !== 'object' || options === null || typeof options.puct !== 'object' || options.puct === null) {
      throw new MctsError('invalid-options', 'Search options must be an object with a puct object');
    }
    const { puct, batchSize } = options;
    if (!Number.isSafeInteger(batchSize) || batchSize < 1) {
      throw new MctsError('invalid-options', `batchSize must be a safe integer ≥ 1, received ${String(batchSize)}`);
    }
    assertExplorationSchedule(puct.exploration);
    assertUnitValue(puct.unvisitedValue, 'unvisitedValue');
    const frozen: BatchedMctsOptions = Object.freeze({
      puct: Object.freeze({ exploration: Object.freeze({ ...puct.exploration }), unvisitedValue: puct.unvisitedValue }),
      batchSize,
    });
    return new BatchedMcts(await prepareNode(root, evaluator), evaluator, frozen);
  }

  get simulations(): number {
    return this.#simulations;
  }

  get batchSize(): number {
    return this.#options.batchSize;
  }

  get rootStatus(): GameStatus {
    return this.rootState.status();
  }

  rootValue(): PerspectiveValue {
    return this.#root.kind === 'expanded' ? this.#root.value : this.#root.terminal;
  }

  rootWdl(): Wdl | null {
    return this.#root.kind === 'expanded' ? this.#root.wdl : null;
  }

  rootStatistics(): readonly RootEdgeStatistics[] {
    return rootEdgeStatistics(this.#root);
  }

  visitDistribution(): ReadonlyMap<MoveId, number> {
    return rootVisitDistribution(this.#root, this.#simulations);
  }

  greedyAction(): MoveId {
    return greedyRootAction(this.#root, this.#simulations);
  }

  describe(): TreeView {
    return describeNode(this.#root);
  }

  /**
   * Runs one batch of at most min(batchSize, limit) simulations
   *
   * Terminal simulations commit as they are found; the evaluated leaves commit together after the evaluator call,
   * so a failure there leaves them all uncommitted and keeps the terminal ones
   *
   * @throws MctsError with code 'reentrant-call', 'terminal-root' or 'invalid-budget'
   * @throws any evaluation or backup error
   */
  async runBatch(limit: number = this.#options.batchSize): Promise<BatchTrace> {
    if (this.#pending) throw new MctsError('reentrant-call', 'A batch is already pending on this search');
    const root = this.#root;
    if (root.kind === 'terminal') {
      throw new MctsError('terminal-root', `Cannot simulate from a finished game (${root.state.fen()})`);
    }
    if (!Number.isSafeInteger(limit) || limit < 1) {
      throw new MctsError('invalid-budget', `A batch limit must be a safe integer ≥ 1, received ${String(limit)}`);
    }
    const size = Math.min(limit, this.#options.batchSize);
    this.#pending = true;
    try {
      const virtual = new Map<TreeEdge, number>();
      const walks: Walk[] = [];
      const states: ChessState[] = [];
      let terminals = 0;
      let collided = false;

      while (walks.length + terminals < size) {
        const walk = this.#walk(root, virtual);
        const leafEdge = walk.edges.at(-1)!;
        const child = leafEdge.child;
        if (child !== null && child.kind === 'terminal') {
          this.#commit([walk], [child.terminal], [null]);
          terminals++;
          continue;
        }
        if (virtual.has(leafEdge)) {
          collided = true;
          break;
        }
        const state = walk.nodes.at(-1)!.state.play(leafEdge.action);
        const status = state.status();
        if (status.kind !== 'ongoing') {
          const node = terminalNode(state, status);
          this.#commit([walk], [node.terminal], [node]);
          terminals++;
          continue;
        }
        walks.push(walk);
        states.push(state);
        for (const edge of walk.edges) virtual.set(edge, (virtual.get(edge) ?? 0) + 1);
      }

      if (walks.length > 0) {
        const evaluations = await readEvaluations(states, this.#evaluator);
        const leaves = states.map((state, i) => expandedNode(state, evaluations[i]!));
        this.#commit(walks, leaves.map((leaf) => leaf.value), leaves);
      }
      return Object.freeze({ simulations: terminals + walks.length, evaluated: walks.length, collided });
    } finally {
      this.#pending = false;
    }
  }

  // Descends to an unexpanded edge or a terminal child, scoring each edge with its batch's virtual losses added
  #walk(root: ExpandedNode, virtual: ReadonlyMap<TreeEdge, number>): Walk {
    const nodes: ExpandedNode[] = [];
    const edges: TreeEdge[] = [];
    let node = root;
    for (;;) {
      const selection = selectPuctAction(
        node.edges.map((edge) => {
          const losses = virtual.get(edge);
          return { action: edge.action, stats: losses === undefined ? edge.stats : applyVirtualLoss(edge.stats, losses) };
        }),
        this.#options.puct,
      );
      const edge = node.edges[selection.index];
      if (edge === undefined) {
        throw new MctsError('invariant-violation', `Selection returned index ${selection.index} outside ${node.edges.length} edges`);
      }
      nodes.push(node);
      edges.push(edge);
      if (edge.child === null || edge.child.kind === 'terminal') return { nodes, edges };
      node = edge.child;
    }
  }

  // Backs up the walks in order, each seeing the ones before it, and writes nothing until every new value is computed
  #commit(walks: readonly Walk[], values: readonly PerspectiveValue[], leaves: readonly (SearchNode | null)[]): void {
    const staged = new Map<TreeEdge, EdgeStats>();
    walks.forEach((walk, i) => {
      const updated = backupPath(
        walk.edges.map((edge, t) => ({ stats: staged.get(edge) ?? edge.stats, player: walk.nodes[t]!.state.sideToMove })),
        values[i]!,
      );
      if (updated.length !== walk.edges.length) {
        throw new MctsError('invariant-violation', `backupPath returned ${updated.length} statistics for ${walk.edges.length} edges`);
      }
      walk.edges.forEach((edge, t) => staged.set(edge, updated[t]!));
    });
    for (const [edge, stats] of staged) edge.stats = stats;
    walks.forEach((walk, i) => {
      const leaf = leaves[i];
      if (leaf !== null && leaf !== undefined) walk.edges.at(-1)!.child = leaf;
    });
    this.#simulations += walks.length;
  }
}

/** A frozen copy of the tree behind a batched search, for the invariant checker; not exported from the package */
export function batchedTreeAccess(search: BatchedMcts): TreeAccess {
  return readTree(search);
}
