// Host side of the GPU PMCTS kernels: compiled once per game, dispatched on caller-owned buffers

import type { GameState } from '../../engine/game.js';
import { PMCTS_C_SCALE, PMCTS_C_VISIT, PMCTS_ETA, RESCALE_EPSILON, THRESHOLD_RESOLUTION } from '../../pmcts/config.js';
import { BUFFER_USAGE, compileKernels, createBuffer, dispatch, f32Bits, type GpuBufferLike, type GpuComputePipelineLike, type GpuDeviceLike } from '../device.js';
import { NONE } from '../chess/layout.js';
import { LC0_BINDINGS } from '../chess/lc0.js';
import { RULES_BINDINGS, runKernel } from '../chess/rules.js';
import { BATCH, EDGE_DATA, EDGE_WORDS, LOG_ZERO, NODE_WORDS, PARTICLE_WORDS, STAT, STAT_WORDS } from './layout.js';
import particleWgsl from './particle.wgsl?raw';
import pmctsWgsl from './pmcts.wgsl?raw';

export const PARTICLE_WORKGROUP_SIZE = 64;
export const PARTICLE_BINDINGS = Object.freeze({ nodes: 0, child: 1, thresh: 2, paths: 3, ends: 4, params: 5 });

export const PMCTS_BINDINGS = Object.freeze({
  treeNodes: 12,
  treeChild: 13,
  treeThresh: 14,
  stats: 15,
  edgeData: 16,
  nodeList: 17,
  batch: 18,
  selPaths: 19,
  selEnds: 20,
  wdl: 21,
  fakeLogits: 22,
  fakeWdl: 23,
});

/** Kernels that run as one workgroup, one invocation per particle */
export const PMCTS_PARTICLE_LIMIT = 256;

/** What the tree kernels need from a game: its kernels, with the bindings of RULES_BINDINGS and LC0_BINDINGS (see pmcts.wgsl's
 * header), and how its positions and moves are packed */
export interface GpuPmctsGame<S extends GameState> {
  readonly name: string;
  /** The game's kernels, which pmcts.wgsl is appended to, and their override constants */
  readonly wgsl: string;
  readonly constants: Readonly<Record<string, number>>;
  /** u32 words per position, and the words holding its parent's index and the key of the move that led to it */
  readonly record: number;
  readonly parentWord: number;
  readonly moveWord: number;
  /** The most legal moves in a position, and the move-list words per position: [count, flags, keys…] */
  readonly maxMoves: number;
  readonly moveListWords: number;
  /** Network input floats and policy logits per position */
  readonly inputSize: number;
  readonly policySize: number;
  /** encode_planes invocations per position */
  readonly encodeInvocations: number;
  /** The table policy_index reads, for a game that has one */
  policyTable?(): Uint32Array;
  /** The positions buffer for a tree of nodeCapacity nodes, the root at 0 and anything it needs from nodeCapacity on, and the
   * root's legal move keys in legalMoveIds() order */
  packRoot(root: S, nodeCapacity: number): { readonly positions: Uint32Array; readonly legalKeys: readonly number[] };
  moveId(key: number): string;
}

const PMCTS_CONSTANTS: Readonly<Record<string, number>> = Object.freeze({
  PARTICLE_LIMIT: PMCTS_PARTICLE_LIMIT,
  NODE_WORDS,
  STAT_WORDS,
  EDGE_WORDS,
  PARTICLE_WORDS,
  NO_CHILD: NONE,
  R: THRESHOLD_RESOLUTION,
  LOG_ZERO,
  C_VISIT: PMCTS_C_VISIT,
  C_SCALE: PMCTS_C_SCALE,
  RESCALE_EPSILON,
  EDGE_KEY: EDGE_DATA.key,
  EDGE_PRIOR: EDGE_DATA.prior,
  EDGE_LOG_TARGET: EDGE_DATA.logTarget,
  EDGE_LOG_QUANTIZED: EDGE_DATA.logQuantized,
  STAT_RAW: STAT.rawValue,
  STAT_V: STAT.v,
  STAT_M: STAT.M,
  B_NODES: BATCH.nodeCount,
  B_EDGES: BATCH.edgeCount,
  B_NEW: BATCH.newCount,
  B_ERRORS: BATCH.errors,
  B_NODE_CAPACITY: BATCH.nodeCapacity,
  B_EDGE_CAPACITY: BATCH.edgeCapacity,
  B_DEPTH: BATCH.maxDepth,
  B_FIRST_NEW: BATCH.firstNew,
  B_EXPAND: BATCH.expand,
});

const ENTRY_POINTS = [
  'refresh_flagged',
  'prepare_batch',
  'make_children',
  'place_children',
  'finish_expansion',
  'encode_planes',
  'fake_network',
  'apply_evaluations',
  'reweight_dedup',
  'backup',
] as const;
type EntryPoint = (typeof ENTRY_POINTS)[number];

/** Every buffer one search iteration touches; see layout.ts */
export interface GpuPmctsBuffers {
  readonly nodes: GpuBufferLike;
  readonly child: GpuBufferLike;
  readonly thresh: GpuBufferLike;
  readonly stats: GpuBufferLike;
  readonly edges: GpuBufferLike;
  /** Tree positions, then the root's game history */
  readonly positions: GpuBufferLike;
  readonly batch: GpuBufferLike;
  readonly paths: GpuBufferLike;
  readonly ends: GpuBufferLike;
  readonly selectParams: GpuBufferLike;
  readonly staging: GpuBufferLike;
  readonly moves: GpuBufferLike;
  /** Particles + 1 words: evaluation targets, then how many are real */
  readonly targets: GpuBufferLike;
  readonly planes: GpuBufferLike;
  readonly policyTable?: GpuBufferLike;
}

export class GpuPmctsKernels<S extends GameState> {
  readonly device: GpuDeviceLike;
  readonly game: GpuPmctsGame<S>;
  readonly #pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>;
  readonly #select: GpuComputePipelineLike;

  private constructor(device: GpuDeviceLike, game: GpuPmctsGame<S>, pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>, select: GpuComputePipelineLike) {
    this.device = device;
    this.game = game;
    this.#pipelines = pipelines;
    this.#select = select;
  }

  // The device stays owned by the caller
  static async create<S extends GameState>(device: GpuDeviceLike, game: GpuPmctsGame<S>): Promise<GpuPmctsKernels<S>> {
    const constants = { ...game.constants, ...PMCTS_CONSTANTS, INPUT_SIZE: game.inputSize, POLICY_SIZE: game.policySize };
    const pipelines = await compileKernels(device, game.wgsl + pmctsWgsl, `pcz-pmcts-${game.name}`, ENTRY_POINTS, constants);
    const { main } = await compileKernels(device, particleWgsl, 'pcz-particle', ['main'], { WORKGROUP_SIZE: PARTICLE_WORKGROUP_SIZE });
    return new GpuPmctsKernels(device, game, pipelines, main);
  }

  async refreshFlagged(b: GpuPmctsBuffers, nodeCapacity: number): Promise<void> {
    await runKernel(this.device, this.#pipelines.refresh_flagged, nodeCapacity, [0, 0, 0, f32Bits(PMCTS_ETA)], [
      [PMCTS_BINDINGS.treeNodes, b.nodes],
      [PMCTS_BINDINGS.treeChild, b.child],
      [PMCTS_BINDINGS.treeThresh, b.thresh],
      [PMCTS_BINDINGS.stats, b.stats],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [PMCTS_BINDINGS.batch, b.batch],
    ]);
  }

  /** Ethan's particle selection; selectParams holds its Params for this iteration */
  async select(b: GpuPmctsBuffers, particles: number): Promise<void> {
    await dispatch(this.device, this.#select, Math.ceil(particles / PARTICLE_WORKGROUP_SIZE), [
      [PARTICLE_BINDINGS.nodes, b.nodes],
      [PARTICLE_BINDINGS.child, b.child],
      [PARTICLE_BINDINGS.thresh, b.thresh],
      [PARTICLE_BINDINGS.paths, b.paths],
      [PARTICLE_BINDINGS.ends, b.ends],
      [PARTICLE_BINDINGS.params, b.selectParams],
    ]);
  }

  async prepareBatch(b: GpuPmctsBuffers, particles: number): Promise<void> {
    await runKernel(this.device, this.#pipelines.prepare_batch, 1, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.selEnds, b.ends],
      [PMCTS_BINDINGS.selPaths, b.paths],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [PMCTS_BINDINGS.batch, b.batch],
      [PMCTS_BINDINGS.treeChild, b.child],
    ]);
  }

  async expand(b: GpuPmctsBuffers, particles: number): Promise<void> {
    await runKernel(this.device, this.#pipelines.make_children, particles, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.batch, b.batch],
      [RULES_BINDINGS.positions, b.positions],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [RULES_BINDINGS.children, b.staging],
    ]);
    await runKernel(this.device, this.#pipelines.place_children, particles, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.batch, b.batch],
      [RULES_BINDINGS.positions, b.staging],
      [RULES_BINDINGS.children, b.positions],
    ]);
    await runKernel(this.device, this.#pipelines.finish_expansion, 1, [particles, 1, this.game.moveListWords, 0], [
      [PMCTS_BINDINGS.batch, b.batch],
      [RULES_BINDINGS.positions, b.positions],
      [RULES_BINDINGS.moves, b.moves],
      [PMCTS_BINDINGS.treeNodes, b.nodes],
      [PMCTS_BINDINGS.treeChild, b.child],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [PMCTS_BINDINGS.stats, b.stats],
      [LC0_BINDINGS.targets, b.targets],
    ]);
  }

  /** The network input for the particles evaluation slots: targets[0…particles) */
  async encode(b: GpuPmctsBuffers, particles: number): Promise<void> {
    await runKernel(this.device, this.#pipelines.encode_planes, particles * this.game.encodeInvocations, [particles, 0, 0, 0], [
      [RULES_BINDINGS.positions, b.positions],
      [LC0_BINDINGS.targets, b.targets],
      [LC0_BINDINGS.planes, b.planes],
    ]);
  }

  async fakeNetwork(planes: GpuBufferLike, batch: number, logits: GpuBufferLike, wdl: GpuBufferLike): Promise<void> {
    await runKernel(this.device, this.#pipelines.fake_network, batch, [batch, 0, 0, 0], [
      [LC0_BINDINGS.planes, planes],
      [PMCTS_BINDINGS.fakeLogits, logits],
      [PMCTS_BINDINGS.fakeWdl, wdl],
    ]);
  }

  async applyEvaluations(b: GpuPmctsBuffers, particles: number, logits: GpuBufferLike, wdl: GpuBufferLike, temperature: number): Promise<void> {
    await runKernel(this.device, this.#pipelines.apply_evaluations, particles, [particles, 0, 0, f32Bits(temperature)], [
      [LC0_BINDINGS.targets, b.targets],
      [RULES_BINDINGS.positions, b.positions],
      [PMCTS_BINDINGS.treeNodes, b.nodes],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [LC0_BINDINGS.logits, logits],
      ...(b.policyTable ? [[LC0_BINDINGS.policyTable, b.policyTable] as const] : []),
      [PMCTS_BINDINGS.wdl, wdl],
      [PMCTS_BINDINGS.stats, b.stats],
    ]);
  }

  async reweightAndBackup(b: GpuPmctsBuffers, particles: number, nodeCapacity: number): Promise<void> {
    await runKernel(this.device, this.#pipelines.reweight_dedup, 1, [particles, 0, 0, f32Bits(PMCTS_ETA)], [
      [PMCTS_BINDINGS.batch, b.batch],
      [PMCTS_BINDINGS.selEnds, b.ends],
      [PMCTS_BINDINGS.treeNodes, b.nodes],
      [PMCTS_BINDINGS.treeChild, b.child],
      [PMCTS_BINDINGS.stats, b.stats],
      [PMCTS_BINDINGS.edgeData, b.edges],
    ]);
    await runKernel(this.device, this.#pipelines.backup, nodeCapacity, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.batch, b.batch],
      [PMCTS_BINDINGS.selEnds, b.ends],
      [PMCTS_BINDINGS.selPaths, b.paths],
      [PMCTS_BINDINGS.treeChild, b.child],
      [PMCTS_BINDINGS.stats, b.stats],
      [PMCTS_BINDINGS.treeNodes, b.nodes],
    ]);
  }

  /** A uniform buffer for Ethan's selection Params, rewritten each iteration */
  createSelectParams(): GpuBufferLike {
    return createBuffer(this.device, 32, 'pcz-pmcts-select-params', BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
  }
}
