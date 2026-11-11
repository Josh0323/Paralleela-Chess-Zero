/**
 * Serial, chess-aware AlphaZero-style MCTS over the Stage 1 PUCT mathematics
 *
 * The tree follows AGZ Methods › Search Algorithm: select to a leaf, expand and evaluate it, back up the value
 * All scoring, tie-breaking, sign handling, and N + 1 arithmetic is delegated to selectPuctAction and backupPath
 * The root is evaluated when the search is created and is not counted as a simulation, so Σ N(root,·) = simulations
 *
 * Each simulation has four phases, and only the last one writes to the tree
 * 1. A synchronous descent that reads the tree
 * 2. At most one awaited evaluator call, which builds a detached leaf
 * 3. A synchronous preparation of every new value, including the frozen trace, which may throw
 * 4. A synchronous commit of plain assignments, which cannot throw
 * A simulation that fails in phases 1–3 therefore leaves the tree exactly as it was
 */

import type { MoveId } from '../chess/move.js';
import { ChessState, type GameStatus } from '../chess/state.js';
import type { Evaluator, Wdl } from '../engine/contract.js';
import type { EdgeStats } from '../search/edge.js';
import { assertUnitValue } from '../search/errors.js';
import { assertExplorationSchedule } from '../search/exploration.js';
import { selectPuctAction, type PuctOptions } from '../search/select.js';
import { backupPath, type PerspectiveValue } from '../search/value.js';
import { MctsError } from './errors.js';
import {
  frozenCopy,
  prepareNode,
  type ExpandedNode,
  type ReadonlySearchNode,
  type SearchNode,
  type TerminalNode,
  type TreeEdge,
} from './node.js';
import {
  describe as describeNode,
  greedyAction as greedyRootAction,
  rootStatistics as rootEdgeStatistics,
  visitDistribution as rootVisitDistribution,
  type RootEdgeStatistics,
  type TreeView,
} from './report.js';

export interface MctsOptions {
  /** Passed unchanged to Stage 1 selectPuctAction; no default is provided */
  readonly puct: PuctOptions;
}

export interface SimulationTrace {
  /** Actions from the root to the leaf */
  readonly path: readonly MoveId[];
  /** 'expanded' for a newly evaluated node, 'terminal-new' or 'terminal-revisit' for a terminal leaf */
  readonly kind: 'expanded' | 'terminal-new' | 'terminal-revisit';
  /** The backed-up leaf value, for the player to move at the leaf */
  readonly leafValue: PerspectiveValue;
}

/**
 * A frozen copy of a search's tree for the invariant checker; not exported from the package
 *
 * The copy shares no mutable object with the live tree, so a holder of it cannot change the search
 */
export interface TreeAccess {
  readonly root: ReadonlySearchNode;
  readonly simulations: number;
}

let readTree: (search: SerialMcts) => TreeAccess;

export class SerialMcts {
  static {
    readTree = (search) => Object.freeze({ root: frozenCopy(search.#root), simulations: search.#simulations });
  }

  /** The state the search was created from, unchanged by the search */
  readonly rootState: ChessState;
  readonly #root: SearchNode;
  readonly #evaluator: Evaluator;
  readonly #options: MctsOptions;
  #simulations = 0;
  #pending = false;

  private constructor(root: SearchNode, evaluator: Evaluator, options: MctsOptions) {
    this.rootState = root.state;
    this.#root = root;
    this.#evaluator = evaluator;
    this.#options = options;
  }

  /**
   * Creates a search and evaluates its root, calling the evaluator exactly once unless the root is terminal
   *
   * Callers who know the game history should pass ChessState.fromSnapshot(...) rather than fromFen
   * A state built from a FEN has no earlier positions, so repetitions before the root cannot be counted
   * A terminal root is allowed; it reports its exact value, and simulations and move choices reject with 'terminal-root'
   *
   * @throws MctsError with code 'invalid-options' for a root that is not a ChessState, an evaluator without evaluate, or malformed options
   * @throws SearchError with code 'invalid-exploration', 'invalid-number', or 'invalid-value' for malformed PUCT options
   * @throws any root evaluation error, in which case no search exists
   */
  static async create(root: ChessState, evaluator: Evaluator, options: MctsOptions): Promise<SerialMcts> {
    if (!(root instanceof ChessState)) {
      throw new MctsError('invalid-options', 'The search root must be a ChessState');
    }
    if (typeof evaluator !== 'object' || evaluator === null || typeof evaluator.evaluate !== 'function') {
      throw new MctsError('invalid-options', 'The evaluator must be an object with an evaluate method');
    }
    if (typeof options !== 'object' || options === null || typeof options.puct !== 'object' || options.puct === null) {
      throw new MctsError('invalid-options', 'Search options must be an object with a puct object');
    }
    const { exploration, unvisitedValue } = options.puct;
    assertExplorationSchedule(exploration);
    assertUnitValue(unvisitedValue, 'unvisitedValue');
    const frozen: MctsOptions = Object.freeze({
      puct: Object.freeze({ exploration: Object.freeze({ ...exploration }), unvisitedValue }),
    });
    const node = await prepareNode(root, evaluator);
    return new SerialMcts(node, evaluator, frozen);
  }

  /** Number of committed simulations, equal to Σ N(root,·) for a nonterminal root */
  get simulations(): number {
    return this.#simulations;
  }

  get rootStatus(): GameStatus {
    return this.rootState.status();
  }

  /** The root's evaluator value (w − l) or its exact terminal value, for the side to move at the root */
  rootValue(): PerspectiveValue {
    return this.#root.kind === 'expanded' ? this.#root.value : this.#root.terminal;
  }

  /** The evaluator's WDL at the root, or null for a terminal root, which is never evaluated */
  rootWdl(): Wdl | null {
    return this.#root.kind === 'expanded' ? this.#root.wdl : null;
  }

  /**
   * Runs one simulation: select to a leaf, expand and evaluate a new leaf or reuse a terminal value, then back up
   *
   * The returned trace is built and frozen before the tree is written
   * Read-only members stay usable while a simulation is pending and see the tree as it was before it
   *
   * @throws MctsError with code 'reentrant-call' while another simulation is pending, including from inside evaluate
   * @throws MctsError with code 'terminal-root' for a finished game
   * @throws any selection, evaluation, or backup error, in which case the tree and the simulation count are unchanged
   */
  async runSimulation(): Promise<SimulationTrace> {
    if (this.#pending) {
      throw new MctsError('reentrant-call', 'A simulation is already pending on this search');
    }
    const root = this.#root;
    if (root.kind === 'terminal') {
      throw new MctsError('terminal-root', `Cannot simulate from a finished game (${root.state.fen()})`);
    }
    this.#pending = true;
    try {
      // Phase 1: descend, reading the tree and writing nothing
      const nodes: ExpandedNode[] = [];
      const indices: number[] = [];
      let node: ExpandedNode = root;
      let leafState: ChessState | null = null;
      let revisited: TerminalNode | null = null;
      for (;;) {
        const selection = selectPuctAction(
          node.edges.map((edge) => ({ action: edge.action, stats: edge.stats })),
          this.#options.puct,
        );
        const edge = node.edges[selection.index];
        if (edge === undefined) {
          throw new MctsError('invariant-violation', `Selection returned index ${selection.index} outside ${node.edges.length} edges`);
        }
        nodes.push(node);
        indices.push(selection.index);
        const child = edge.child;
        if (child === null) {
          leafState = node.state.play(edge.action);
          break;
        }
        if (child.kind === 'terminal') {
          revisited = child;
          break;
        }
        node = child;
      }

      // Phase 2: build the new leaf without attaching it
      let newLeaf: SearchNode | null = null;
      let leafValue: PerspectiveValue;
      let kind: SimulationTrace['kind'];
      if (leafState !== null) {
        newLeaf = await prepareNode(leafState, this.#evaluator);
        leafValue = newLeaf.kind === 'terminal' ? newLeaf.terminal : newLeaf.value;
        kind = newLeaf.kind === 'terminal' ? 'terminal-new' : 'expanded';
      } else {
        leafValue = revisited!.terminal;
        kind = 'terminal-revisit';
      }

      // Phase 3: compute every new value, still writing nothing
      const targets = nodes.map((parent, t) => parent.edges[indices[t]!]!);
      // Stage 1 computes the new statistics, including signs and N + 1, and checks that players alternate
      const updated = backupPath(
        targets.map((edge, t) => ({ stats: edge.stats, player: nodes[t]!.state.sideToMove })),
        leafValue,
      );
      if (updated.length !== targets.length) {
        throw new MctsError('invariant-violation', `backupPath returned ${updated.length} statistics for ${targets.length} edges`);
      }
      const trace: SimulationTrace = Object.freeze({
        path: Object.freeze(targets.map((edge) => edge.action)),
        kind,
        leafValue: Object.freeze({ value: leafValue.value, player: leafValue.player }),
      });
      const leafEdge = newLeaf === null ? null : targets[targets.length - 1]!;

      // Phase 4: commit
      this.#commit(targets, updated, leafEdge, newLeaf);
      return trace;
    } finally {
      this.#pending = false;
    }
  }

  /**
   * Runs count simulations in sequence
   *
   * Each simulation is atomic, but the batch is not: if simulation j fails, simulations 1..j−1 stay committed
   *
   * @throws MctsError with code 'reentrant-call' while a simulation is pending
   * @throws MctsError with code 'invalid-budget' unless count is a nonnegative safe integer
   * @throws any runSimulation error
   */
  async runSimulations(count: number): Promise<void> {
    if (this.#pending) {
      throw new MctsError('reentrant-call', 'A simulation is already pending on this search');
    }
    if (!Number.isSafeInteger(count) || count < 0) {
      throw new MctsError('invalid-budget', `Simulation count must be a nonnegative safe integer, received ${String(count)}`);
    }
    for (let i = 0; i < count; i++) {
      await this.runSimulation();
    }
  }

  rootStatistics(): readonly RootEdgeStatistics[] {
    return rootEdgeStatistics(this.#root);
  }

  /** Root visit counts divided by their sum, over every legal root move; this is π at τ = 1 */
  visitDistribution(): ReadonlyMap<MoveId, number> {
    return rootVisitDistribution(this.#root, this.#simulations);
  }

  /** argmax N(root, a); ties go to the larger prior, then the smaller MoveId */
  greedyAction(): MoveId {
    return greedyRootAction(this.#root, this.#simulations);
  }

  /** Deep-frozen plain-data copy of the whole tree, for tests and diagnostics */
  describe(): TreeView {
    return describeNode(this.#root);
  }

  // Assignments to unfrozen internal objects only: no calls, no allocation, no getters, so nothing here can throw
  #commit(targets: readonly TreeEdge[], updated: readonly EdgeStats[], leafEdge: TreeEdge | null, newLeaf: SearchNode | null): void {
    for (let t = 0; t < targets.length; t++) targets[t]!.stats = updated[t]!;
    if (leafEdge !== null) leafEdge.child = newLeaf;
    // A simulation counter, not a visit count; it is bounded by Σ N(root,·)
    this.#simulations = this.#simulations + 1;
  }
}

/** A frozen copy of the tree behind a search, for assertTreeInvariants; not exported from the package */
export function treeAccess(search: SerialMcts): TreeAccess {
  return readTree(search);
}
