// One simulation: a read-only descent, at most one evaluator call that builds a detached leaf, then every new value is
// computed before a commit of plain assignments, so a simulation that fails at any point leaves the tree unchanged
// The root is evaluated at creation and is not a simulation, so Σ N(root,·) = simulations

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
  readonly puct: PuctOptions;
}

export interface SimulationTrace {
  readonly path: readonly MoveId[];
  readonly kind: 'expanded' | 'terminal-new' | 'terminal-revisit';
  /** For the player to move at the leaf */
  readonly leafValue: PerspectiveValue;
}

// A frozen copy of the tree for the invariant checker, so the checker cannot change the search
export interface TreeAccess {
  readonly root: ReadonlySearchNode;
  readonly simulations: number;
}

let readTree: (search: SerialMcts) => TreeAccess;

export class SerialMcts {
  static {
    readTree = (search) => Object.freeze({ root: frozenCopy(search.#root), simulations: search.#simulations });
  }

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

  // Pass ChessState.fromSnapshot(...) when the game history is known: a FEN start cannot count earlier repetitions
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

  /** null for a terminal root, which is never evaluated */
  rootWdl(): Wdl | null {
    return this.#root.kind === 'expanded' ? this.#root.wdl : null;
  }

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
      // Descend, reading the tree and writing nothing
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

      // Build the new leaf without attaching it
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

      // Compute every new value, still writing nothing
      const targets = nodes.map((parent, t) => parent.edges[indices[t]!]!);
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

      this.#commit(targets, updated, leafEdge, newLeaf);
      return trace;
    } finally {
      this.#pending = false;
    }
  }

  // Each simulation is atomic, but the run is not: if simulation j fails, the ones before it stay committed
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

  /** Root visit counts divided by their sum, over every legal root move (π at τ = 1) */
  visitDistribution(): ReadonlyMap<MoveId, number> {
    return rootVisitDistribution(this.#root, this.#simulations);
  }

  /** argmax N(root, a); ties go to the larger prior, then the smaller MoveId */
  greedyAction(): MoveId {
    return greedyRootAction(this.#root, this.#simulations);
  }

  /** Plain-data copy of the whole tree */
  describe(): TreeView {
    return describeNode(this.#root);
  }

  // Assignments to unfrozen internal objects only: no calls, no allocation, no getters, so nothing here can throw
  #commit(targets: readonly TreeEdge[], updated: readonly EdgeStats[], leafEdge: TreeEdge | null, newLeaf: SearchNode | null): void {
    for (let t = 0; t < targets.length; t++) targets[t]!.stats = updated[t]!;
    if (leafEdge !== null) leafEdge.child = newLeaf;
    this.#simulations = this.#simulations + 1;
  }
}

export function treeAccess(search: SerialMcts): TreeAccess {
  return readTree(search);
}
