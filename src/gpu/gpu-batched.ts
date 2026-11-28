/**
 * GpuBatchedMcts: batched PUCT with virtual loss whose gather phase runs on the GPU (docs/MILESTONE3_GPU_DESCENT_SPEC.md §5.3, §6, §7)
 *
 * This is GPU-resident DESCENT, not GPU MCTS: selection, virtual loss, descent, collision and terminal-child detection run in the
 * descent kernel; chess rules, evaluation, expansion and backup run on the CPU with the same code BatchedMcts uses, and the CPU
 * tree stays authoritative (§1.2). The control flow reimplements BatchedMcts.runBatch (src/mcts/batched.ts, b433cb1), which is
 * not modified; G16 and REF-1 enforce that both give identical trees, evaluator calls and BatchTraces.
 *
 * One batch: S1 (zero last batch's virtual losses, grow arena or tables), then rounds. A round gathers walks in order on the GPU
 * from the current tree and CPU virtual-loss map. The host processes its records in order, exactly as BatchedMcts would:
 * - a TERMINAL_CHILD record is committed at once (S3) and ends the round;
 * - a LEAF record whose new state is terminal is committed at once (S3); every later record of the round is discarded and the GPU
 *   virtual losses are rewritten from the CPU map, because the committed backup changed the statistics those walks saw;
 * - any other LEAF record becomes pending, and its path takes one virtual loss in the CPU map.
 * A COLLISION stop ends gathering only if no record of the round was discarded; otherwise the next round re-detects it.
 * Then one evaluator call, expansion and the in-order commit of all pending walks (S4), exactly as BatchedMcts.#commit.
 */

import type { MoveId } from '../chess/move.js';
import { ChessState, type GameStatus } from '../chess/state.js';
import type { Evaluator, Wdl } from '../engine/contract.js';
import type { BatchTrace } from '../mcts/batched.js';
import { MctsError } from '../mcts/errors.js';
import { readEvaluations } from '../mcts/evaluation.js';
import { expandedNode, frozenCopy, prepareNode, terminalNode, type ExpandedNode, type SearchNode, type TreeEdge } from '../mcts/node.js';
import {
  describe as describeNode,
  greedyAction as greedyRootAction,
  rootStatistics as rootEdgeStatistics,
  visitDistribution as rootVisitDistribution,
  type RootEdgeStatistics,
  type TreeView,
} from '../mcts/report.js';
import type { TreeAccess } from '../mcts/serial.js';
import { applyVirtualLoss, type EdgeStats } from '../search/edge.js';
import { assertUnitValue } from '../search/errors.js';
import { assertExplorationSchedule } from '../search/exploration.js';
import { selectPuctAction, type PuctOptions } from '../search/select.js';
import { backupPath, type PerspectiveValue } from '../search/value.js';
import { GpuTreeArena, MAX_LEGAL_MOVES, TreeMirror } from './arena.js';
import { GpuDescender, type DescentRound } from './descend.js';
import { DESCEND_STATUS, WALK_KIND } from './descend.wgsl.js';
import { GpuDescentError, type GpuDescentErrorCode } from './descent-errors.js';
import { maxStorageBytes, type GpuDeviceLike } from './device.js';
import { GpuSelectionError } from './errors.js';
import { MAX_TABLE_LENGTH, MAX_VISITS } from './layout.js';
import { buildSelectionTables, type SelectionTables } from './tables.js';
import { uploadSelectionTables, type GpuSelectionTables } from './upload.js';

export interface GpuBatchedMctsOptions {
  readonly puct: PuctOptions;
  /** Most simulations per batch; 1..256 in Phase A (§3.5) */
  readonly batchSize: number;
}

export interface GpuBatchedMctsGpu {
  readonly device: GpuDeviceLike;
  /** Most edges in one walk; default 256, at most 1024 (§3.5) */
  readonly maxDepth?: number;
  readonly initialCapacity?: { readonly nodes: number; readonly edges: number };
}

/** What a round hook sees: the state the round was dispatched from, before the host processed any record */
export interface RoundInfo {
  readonly root: ExpandedNode;
  /** The CPU virtual-loss map when the round was dispatched */
  readonly virtual: ReadonlyMap<TreeEdge, number>;
  readonly want: number;
  readonly pathCapacity: number;
  /** Revision 1: the forced prefix of walk 0 (edge slots), empty when none (§17.3) */
  readonly prefix: Uint32Array;
  readonly options: PuctOptions;
  readonly selection: SelectionTables;
  readonly tables: GpuSelectionTables;
  readonly arena: GpuTreeArena;
  readonly mirror: TreeMirror;
}

/**
 * Test-only hooks (§10); production callers pass none
 *
 * kernelSource runs a D1–D8 mutant; roundSource replaces the GPU round with a test-supplied one (REF-1 drives this exact host loop
 * with CPU reference rounds); beforeRound and afterRound observe the sync points of §6 (G15)
 */
export interface GpuBatchedMctsTestHooks {
  readonly kernelSource?: string;
  readonly diagnostics?: boolean;
  readonly roundSource?: (info: RoundInfo) => Promise<DescentRound>;
  readonly beforeRound?: (info: RoundInfo) => void | Promise<void>;
  readonly afterRound?: (info: RoundInfo, round: DescentRound) => void | Promise<void>;
}

/** Counts of the §5.3 protocol events, for reports */
export interface ProtocolCounts {
  readonly batches: number;
  readonly rounds: number;
  readonly terminalChildStops: number;
  readonly newTerminalTruncations: number;
  readonly discardedRecords: number;
  readonly collisions: number;
  readonly collisionsAfterTruncation: number;
  /** Revision 1 (§17.6) */
  readonly ambiguityResolutions: number;
  readonly ambiguityIgnoredAfterTruncation: number;
  readonly forcedPrefixRounds: number;
  readonly maxResolutionsPerWalk: number;
  readonly resolutionsAfterRestart: number;
}

interface Walk {
  readonly nodes: readonly ExpandedNode[];
  readonly edges: readonly TreeEdge[];
}

const DEFAULT_MAX_DEPTH = 256;
const MAX_MAX_DEPTH = 1024;
const MAX_BATCH = 256;

let readTree: (search: GpuBatchedMcts) => TreeAccess;
let readArena: (search: GpuBatchedMcts) => GpuTreeArena;

export class GpuBatchedMcts {
  static {
    readTree = (search) => Object.freeze({ root: frozenCopy(search.#root), simulations: search.#simulations });
    readArena = (search) => search.#arena;
  }

  readonly rootState: ChessState;
  readonly #root: SearchNode;
  readonly #evaluator: Evaluator;
  readonly #options: GpuBatchedMctsOptions;
  readonly #device: GpuDeviceLike;
  readonly #maxDepth: number;
  readonly #mirror: TreeMirror;
  readonly #arena: GpuTreeArena;
  readonly #descender: GpuDescender;
  readonly #hooks: GpuBatchedMctsTestHooks;
  #selection: SelectionTables | null = null;
  #tables: GpuSelectionTables | null = null;
  readonly #retiredTables: GpuSelectionTables[] = [];
  /** Virtual-loss slots written during the current or previous batch, zeroed at the next S1 */
  readonly #touched = new Set<number>();
  #simulations = 0;
  #pending = false;
  #failed: GpuDescentError | null = null;
  #disposed = false;
  readonly #counts = {
    batches: 0,
    rounds: 0,
    terminalChildStops: 0,
    newTerminalTruncations: 0,
    discardedRecords: 0,
    collisions: 0,
    collisionsAfterTruncation: 0,
    ambiguityResolutions: 0,
    ambiguityIgnoredAfterTruncation: 0,
    forcedPrefixRounds: 0,
    maxResolutionsPerWalk: 0,
    resolutionsAfterRestart: 0,
  };

  private constructor(
    root: SearchNode,
    evaluator: Evaluator,
    options: GpuBatchedMctsOptions,
    gpu: { device: GpuDeviceLike; maxDepth: number },
    parts: { mirror: TreeMirror; arena: GpuTreeArena; descender: GpuDescender },
    hooks: GpuBatchedMctsTestHooks,
  ) {
    this.rootState = root.state;
    this.#root = root;
    this.#evaluator = evaluator;
    this.#options = options;
    this.#device = gpu.device;
    this.#maxDepth = gpu.maxDepth;
    this.#mirror = parts.mirror;
    this.#arena = parts.arena;
    this.#descender = parts.descender;
    this.#hooks = hooks;
  }

  /**
   * Creates a search, evaluates its root in a batch of one, and uploads the arena
   *
   * @throws MctsError with code 'invalid-options' for a bad root, evaluator, options or batchSize (as BatchedMcts.create)
   * @throws GpuDescentError 'invalid-options' for bad GPU options or a batchSize above 256, or a GPU error code
   */
  static async create(
    root: ChessState,
    evaluator: Evaluator,
    options: GpuBatchedMctsOptions,
    gpu: GpuBatchedMctsGpu,
    hooks: GpuBatchedMctsTestHooks = {},
  ): Promise<GpuBatchedMcts> {
    // The same checks, in the same order and with the same errors, as BatchedMcts.create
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
    const frozen: GpuBatchedMctsOptions = Object.freeze({
      puct: Object.freeze({ exploration: Object.freeze({ ...puct.exploration }), unvisitedValue: puct.unvisitedValue }),
      batchSize,
    });

    // GPU options (§3.5)
    if (batchSize > MAX_BATCH) throw new GpuDescentError('invalid-options', `batchSize ${batchSize} exceeds the Phase A limit of ${MAX_BATCH}`);
    if (typeof gpu !== 'object' || gpu === null || typeof gpu.device !== 'object' || gpu.device === null) {
      throw new GpuDescentError('invalid-options', 'GPU options must be an object with a device');
    }
    const maxDepth = gpu.maxDepth ?? DEFAULT_MAX_DEPTH;
    if (!Number.isSafeInteger(maxDepth) || maxDepth < 1 || maxDepth > MAX_MAX_DEPTH) {
      throw new GpuDescentError('invalid-options', `maxDepth must be an integer in 1..${MAX_MAX_DEPTH}, received ${String(maxDepth)}`);
    }

    const rootNode = await prepareNode(root, evaluator);
    const mirror = new TreeMirror(rootNode, gpu.initialCapacity);
    const device = gpu.device;
    let arena: GpuTreeArena | null = null;
    try {
      const descender = await GpuDescender.create(device, hooks.kernelSource === undefined ? {} : { kernelSource: hooks.kernelSource });
      arena = await GpuTreeArena.create(device, mirror);
      return new GpuBatchedMcts(rootNode, evaluator, frozen, { device, maxDepth }, { mirror, arena, descender }, hooks);
    } catch (error) {
      arena?.destroy();
      throw asDescentError(error);
    }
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

  /** The error that poisoned the search, or null */
  get failure(): GpuDescentError | null {
    return this.#failed;
  }

  get protocolCounts(): ProtocolCounts {
    return { ...this.#counts };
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

  /** Destroys the arena and tables; the device stays the caller's. Read-only reporting still works on the CPU tree */
  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#arena.destroy();
    this.#tables?.destroy();
    for (const t of this.#retiredTables.splice(0)) t.destroy();
  }

  /**
   * Runs one batch of at most min(batchSize, limit) simulations, with the BatchedMcts.runBatch contract
   *
   * @throws MctsError with code 'reentrant-call', 'terminal-root' or 'invalid-budget', or any evaluation or backup error, as BatchedMcts
   * @throws GpuDescentError 'disposed', 'gpu-failed', 'bound-exceeded' or 'capacity-exceeded' (before any GPU write of the batch),
   *         or a GPU failure code, which poisons the search
   */
  async runBatch(limit: number = this.#options.batchSize): Promise<BatchTrace> {
    if (this.#pending) throw new MctsError('reentrant-call', 'A batch is already pending on this search');
    if (this.#disposed) throw new GpuDescentError('disposed', 'The search has been disposed');
    if (this.#failed !== null) throw new GpuDescentError('gpu-failed', `The search was stopped by an earlier GPU failure: ${this.#failed.message}`, { cause: this.#failed });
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
      await this.#startBatch(root, size);
      this.#counts.batches++;
      const virtual = new Map<TreeEdge, number>();
      const walks: Walk[] = [];
      const states: ChessState[] = [];
      let terminals = 0;
      let collided = false;
      // Revision 1 (§17.3, §17.4): the forced prefix of the next round's walk 0, and resolution bookkeeping
      let prefix: Uint32Array = new Uint32Array(0);
      let restarted = false;
      let chain = 0;

      while (walks.length + terminals < size && !collided) {
        const want = size - walks.length - terminals;
        const round = await this.#round(root, virtual, want, prefix);
        this.#counts.rounds++;
        if (prefix.length > 0) this.#counts.forcedPrefixRounds++;
        const code = round.status.code;
        if (code !== DESCEND_STATUS.FULL && code !== DESCEND_STATUS.COLLISION && code !== DESCEND_STATUS.TERMINAL_CHILD && code !== DESCEND_STATUS.AMBIGUOUS) {
          throw this.#poison(new GpuDescentError('kernel-status', `The descent kernel stopped with status ${code} (node ${round.status.failNode}, detail ${round.status.failDetail})`));
        }
        let truncated = false;
        let index = 0;
        for (; index < round.records.length; index++) {
          const record = round.records[index]!;
          const walk = this.#decodeWalk(root, round, record.pathStart, record.pathLength, record.leafSlot);
          const leafEdge = walk.edges.at(-1)!;
          const child = leafEdge.child;
          if (record.kind === WALK_KIND.TERMINAL_CHILD) {
            if (child === null || child.kind !== 'terminal' || index !== round.records.length - 1 || code !== DESCEND_STATUS.TERMINAL_CHILD) {
              throw this.#poison(new GpuDescentError('invalid-walk', `Walk ${index} is marked TERMINAL_CHILD but does not end at a terminal child as the last record`));
            }
            this.#commit([walk], [child.terminal], [null]);
            terminals++;
            this.#counts.terminalChildStops++;
            continue;
          }
          if (record.kind !== WALK_KIND.LEAF || child !== null) {
            throw this.#poison(new GpuDescentError('invalid-walk', `Walk ${index} (kind ${record.kind}) does not end at an unexpanded edge`));
          }
          // BatchedMcts ends gathering here; the kernel must have reported this as COLLISION instead
          if (virtual.has(leafEdge)) throw this.#poison(new GpuDescentError('invalid-walk', `Walk ${index} ends at edge ${leafEdge.action}, which already holds virtual loss`));
          const state = walk.nodes.at(-1)!.state.play(leafEdge.action);
          const status = state.status();
          if (status.kind !== 'ongoing') {
            const node = terminalNode(state, status);
            this.#commit([walk], [node.terminal], [node]);
            terminals++;
            this.#counts.newTerminalTruncations++;
            truncated = true;
            index++;
            break;
          }
          walks.push(walk);
          states.push(state);
          for (const edge of walk.edges) virtual.set(edge, (virtual.get(edge) ?? 0) + 1);
        }
        const discarded = round.records.length - index;
        this.#counts.discardedRecords += discarded;
        if (truncated) restarted = true;
        const usedPrefix = prefix;
        prefix = new Uint32Array(0);
        if (code === DESCEND_STATUS.COLLISION) {
          if (truncated) this.#counts.collisionsAfterTruncation++;
          else {
            const walk = this.#decodeWalk(root, round, round.status.failNode, round.status.failDetail, null);
            const leaf = walk.edges.at(-1)!;
            if (leaf.child !== null || !virtual.has(leaf)) throw this.#poison(new GpuDescentError('invalid-walk', `The kernel reported a collision at edge ${leaf.action}, which holds no virtual loss`));
            collided = true;
            this.#counts.collisions++;
          }
        } else if (code === DESCEND_STATUS.FULL && round.records.length !== want) {
          throw this.#poison(new GpuDescentError('invalid-walk', `FULL with ${round.records.length} of ${want} walks`));
        } else if (code === DESCEND_STATUS.AMBIGUOUS) {
          if (truncated) {
            // §17.4 (1): the partial walk saw statistics that a terminal commit has since changed
            this.#counts.ambiguityIgnoredAfterTruncation++;
            chain = 0;
          } else {
            const start = round.status.failNode;
            const length = round.status.failDetail;
            // §17.4 (3): the kernel must not stop inside the forced prefix of the walk it was resuming
            if (round.records.length === 0 && length < usedPrefix.length) {
              throw this.#poison(new GpuDescentError('kernel-status', `AMBIGUOUS after ${length} steps inside a forced prefix of ${usedPrefix.length}`));
            }
            if (round.records.length >= want) throw this.#poison(new GpuDescentError('invalid-walk', `AMBIGUOUS after ${round.records.length} of ${want} walks`));
            prefix = this.#resolve(root, round, start, length, virtual);
            chain = round.records.length === 0 && usedPrefix.length > 0 ? chain + 1 : 1;
            this.#counts.ambiguityResolutions++;
            if (restarted) this.#counts.resolutionsAfterRestart++;
            this.#counts.maxResolutionsPerWalk = Math.max(this.#counts.maxResolutionsPerWalk, chain);
          }
        } else {
          chain = 0;
        }
        // Make the GPU virtual losses equal the CPU map again: drops a truncated walk's and every discarded walk's reservations
        this.#syncVirtualLoss(round, virtual);
      }

      try {
        if (walks.length > 0) {
          const evaluations = await readEvaluations(states, this.#evaluator);
          const leaves = states.map((state, i) => expandedNode(state, evaluations[i]!));
          this.#commit(walks, leaves.map((leaf) => leaf.value), leaves);
        }
      } catch (error) {
        // As in BatchedMcts, pending walks stay uncommitted and terminal commits stay; the arena still follows the CPU tree
        if (this.#failed === null) await this.#settle().catch(() => undefined);
        throw error;
      }
      await this.#settle();
      return Object.freeze({ simulations: terminals + walks.length, evaluated: walks.length, collided });
    } finally {
      this.#pending = false;
    }
  }

  // S1: every check first (nothing changes if one fails), then zero last batch's virtual losses, grow, and refresh the tables
  async #startBatch(root: ExpandedNode, size: number): Promise<void> {
    let rootVisits = 0;
    for (const edge of root.edges) rootVisits += edge.stats.visits;
    if (rootVisits + size > MAX_VISITS) throw new GpuDescentError('bound-exceeded', `Root visits ${rootVisits} + batch ${size} exceed ${MAX_VISITS}`);
    const length = rootVisits + size + 1;
    if (length > MAX_TABLE_LENGTH) throw new GpuDescentError('bound-exceeded', `Tables of length ${length} exceed ${MAX_TABLE_LENGTH}`);
    if (this.#mirror.maxNodeDepth + 2 > this.#maxDepth) {
      throw new GpuDescentError('bound-exceeded', `The tree is ${this.#mirror.maxNodeDepth} deep, so a walk could exceed maxDepth ${this.#maxDepth}`);
    }
    let selection = this.#selection;
    if (selection === null || selection.length < length) {
      const grown = Math.min(MAX_TABLE_LENGTH, Math.max(length, 2 * (selection?.length ?? 0), 64));
      try {
        selection = buildSelectionTables(this.#options.puct, grown);
      } catch (error) {
        throw new GpuDescentError('bound-exceeded', `Selection tables of length ${grown}: ${(error as Error).message}`, { cause: error });
      }
    }
    this.#mirror.ensureCapacity(size, size * MAX_LEGAL_MOVES, maxStorageBytes(this.#device.limits));

    for (const slot of this.#touched) this.#mirror.setVirtualLoss(slot, 0);
    this.#touched.clear();
    await this.#gpu(async () => {
      if (selection !== this.#selection) {
        const tables = await uploadSelectionTables(this.#device, selection);
        if (this.#tables !== null) this.#retiredTables.push(this.#tables);
        this.#selection = selection;
        this.#tables = tables;
      }
      await this.#arena.flush();
    });
  }

  /**
   * §17.4: the ambiguous step is selected on the CPU with BatchedMcts.#walk's exact call (Stage 1 selectPuctAction on the
   * authoritative f64 statistics, each adjusted by the CPU virtual-loss map, Stage 1 tie-break); returns the next forced prefix
   */
  #resolve(root: ExpandedNode, round: DescentRound, start: number, length: number, virtual: ReadonlyMap<TreeEdge, number>): Uint32Array {
    const invalid = (detail: string) => this.#poison(new GpuDescentError('invalid-walk', `Ambiguous walk at path position ${start}: ${detail}`));
    if (!Number.isSafeInteger(length) || length < 0 || !Number.isSafeInteger(start) || start < 0 || start + length > round.paths.length) {
      throw invalid(`length ${length} does not fit the ${round.paths.length} path entries`);
    }
    const slots: number[] = [];
    let node: ExpandedNode = root;
    for (let t = 0; t < length; t++) {
      const slot = round.paths[start + t]!;
      const index = this.#mirror.nodeIndex(node)!;
      const edge = node.edges[slot - this.#mirror.edgeStart(index)];
      if (edge === undefined || this.#mirror.edge(slot) !== edge) throw invalid(`step ${t} selects slot ${slot}, outside node ${index}'s edges`);
      if (edge.child === null || edge.child.kind !== 'expanded') throw invalid(`step ${t} ends at edge ${edge.action}, which has no expanded child`);
      slots.push(slot);
      node = edge.child;
    }
    const selection = selectPuctAction(
      node.edges.map((edge) => {
        const losses = virtual.get(edge);
        return { action: edge.action, stats: losses === undefined ? edge.stats : applyVirtualLoss(edge.stats, losses) };
      }),
      this.#options.puct,
    );
    const chosen = node.edges[selection.index];
    if (chosen === undefined) throw new MctsError('invariant-violation', `Selection returned index ${selection.index} outside ${node.edges.length} edges`);
    slots.push(this.#mirror.edgeSlot(chosen)!);
    return Uint32Array.from(slots);
  }

  async #round(root: ExpandedNode, virtual: ReadonlyMap<TreeEdge, number>, want: number, prefix: Uint32Array): Promise<DescentRound> {
    await this.#gpu(() => this.#arena.flush());
    const info: RoundInfo = {
      root,
      virtual: new Map(virtual),
      want,
      pathCapacity: want * (this.#mirror.maxNodeDepth + 1),
      prefix,
      options: this.#options.puct,
      selection: this.#selection!,
      tables: this.#tables!,
      arena: this.#arena,
      mirror: this.#mirror,
    };
    await this.#hooks.beforeRound?.(info);
    const source = this.#hooks.roundSource;
    const round = await this.#gpu(async () => {
      const result =
        source !== undefined
          ? await source(info)
          : await this.#descender.round(this.#arena, info.tables, { want, maxDepth: this.#maxDepth, pathCapacity: info.pathCapacity, diagnostics: this.#hooks.diagnostics === true, prefix });
      // The readback completed, so buffers retired by growth are no longer referenced by queued work
      this.#arena.releaseRetired();
      for (const t of this.#retiredTables.splice(0)) t.destroy();
      return result;
    });
    await this.#hooks.afterRound?.(info, round);
    return round;
  }

  // §7.2 structural validation of one walk of a round
  #decodeWalk(root: ExpandedNode, round: DescentRound, start: number, length: number, leafSlot: number | null): Walk {
    const invalid = (detail: string) => this.#poison(new GpuDescentError('invalid-walk', `Walk at path position ${start}: ${detail}`));
    if (!Number.isSafeInteger(length) || length < 1 || !Number.isSafeInteger(start) || start < 0 || start + length > round.paths.length) {
      throw invalid(`length ${length} does not fit the ${round.paths.length} path entries`);
    }
    const nodes: ExpandedNode[] = [];
    const edges: TreeEdge[] = [];
    let node: ExpandedNode = root;
    for (let t = 0; t < length; t++) {
      const slot = round.paths[start + t]!;
      const index = this.#mirror.nodeIndex(node);
      if (index === undefined) throw invalid(`step ${t} reaches a node outside the arena`);
      const local = slot - this.#mirror.edgeStart(index);
      const edge = node.edges[local];
      if (edge === undefined || this.#mirror.edge(slot) !== edge) throw invalid(`step ${t} selects slot ${slot}, outside node ${index}'s edges`);
      nodes.push(node);
      edges.push(edge);
      if (t < length - 1) {
        if (edge.child === null || edge.child.kind !== 'expanded') throw invalid(`step ${t} continues past edge ${edge.action}, which has no expanded child`);
        node = edge.child;
      } else if (leafSlot !== null && leafSlot !== slot) {
        throw invalid(`leafSlot ${leafSlot} is not the last slot ${slot}`);
      }
    }
    return { nodes, edges };
  }

  // BatchedMcts.#commit, unchanged: back up the walks in order, each seeing the ones before it, and write nothing until every value
  // is computed; then mirror every committed path (S3/S4)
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
    for (const walk of walks) this.#mirror.syncPath(walk.nodes, walk.edges);
  }

  // End of a batch (S4): the batch's virtual losses are dropped, as BatchedMcts drops its per-batch map, and every change is written
  async #settle(): Promise<void> {
    for (const slot of this.#touched) this.#mirror.setVirtualLoss(slot, 0);
    this.#touched.clear();
    await this.#gpu(() => this.#arena.flush());
  }

  // After a round: every slot the round touched gets the CPU map's count, so the GPU copy equals the CPU map at the next dispatch
  #syncVirtualLoss(round: DescentRound, virtual: ReadonlyMap<TreeEdge, number>): void {
    const slots = new Set<number>();
    // First replay what the kernel wrote (one virtual loss per edge of every LEAF record), so the mirror equals the GPU buffer
    for (const record of round.records) {
      for (let t = 0; t < record.pathLength; t++) {
        const slot = round.paths[record.pathStart + t]!;
        slots.add(slot);
        if (record.kind === WALK_KIND.LEAF) this.#mirror.recordGpuVirtualLoss(slot, this.#mirror.virtualLoss(slot) + 1);
      }
    }
    for (const edge of virtual.keys()) slots.add(this.#mirror.edgeSlot(edge)!);
    for (const slot of slots) {
      if (slot >= this.#mirror.edgeCount) continue;
      this.#mirror.setVirtualLoss(slot, virtual.get(this.#mirror.edge(slot)!) ?? 0);
      this.#touched.add(slot);
    }
  }

  async #gpu<T>(work: () => Promise<T>): Promise<T> {
    try {
      return await work();
    } catch (error) {
      throw this.#poison(error);
    }
  }

  #poison(error: unknown): GpuDescentError {
    const wrapped = asDescentError(error);
    this.#failed ??= wrapped;
    return wrapped;
  }
}

function asDescentError(error: unknown): GpuDescentError {
  if (error instanceof GpuDescentError) return error;
  if (error instanceof GpuSelectionError) {
    const code: GpuDescentErrorCode = error.code === 'device-lost' ? 'device-lost' : error.code === 'readback-failed' ? 'readback-failed' : error.code === 'device-limits' ? 'device-limits' : 'webgpu-error';
    return new GpuDescentError(code, error.message, { cause: error });
  }
  return new GpuDescentError('webgpu-error', error instanceof Error ? error.message : String(error), { cause: error });
}

/** A frozen copy of the tree behind a GPU batched search, for the invariant checker; not exported from the package */
export function gpuBatchedTreeAccess(search: GpuBatchedMcts): TreeAccess {
  return readTree(search);
}

/** The search's arena, for the consistency checks of G15 and ARENA-1; not exported from the package */
export function gpuBatchedArena(search: GpuBatchedMcts): GpuTreeArena {
  return readArena(search);
}
