// Host side of the GPU PMCTS kernels: compiled once, dispatched on caller-owned buffers

import { PMCTS_ETA } from '../../pmcts/config.js';
import { BUFFER_USAGE, compileKernels, createBuffer, dispatch, f32Bits, type GpuBufferLike, type GpuComputePipelineLike, type GpuDeviceLike } from '../device.js';
import { LC0_BINDINGS } from '../chess/lc0.wgsl.js';
import { MOVE_LIST_WORDS } from '../chess/layout.js';
import { runKernel } from '../chess/rules.js';
import { RULES_BINDINGS } from '../chess/rules.wgsl.js';
import { PARTICLE_BINDINGS, PARTICLE_WGSL, PARTICLE_WORKGROUP_SIZE } from './particle.wgsl.js';
import { PMCTS_BINDINGS, PMCTS_WGSL } from './pmcts.wgsl.js';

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
  readonly policyTable: GpuBufferLike;
}

export class GpuPmctsKernels {
  readonly device: GpuDeviceLike;
  readonly #pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>;
  readonly #select: GpuComputePipelineLike;

  private constructor(device: GpuDeviceLike, pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>, select: GpuComputePipelineLike) {
    this.device = device;
    this.#pipelines = pipelines;
    this.#select = select;
  }

  // The device stays owned by the caller
  static async create(device: GpuDeviceLike): Promise<GpuPmctsKernels> {
    const pipelines = await compileKernels(device, PMCTS_WGSL, 'pcz-pmcts', ENTRY_POINTS);
    const { main } = await compileKernels(device, PARTICLE_WGSL, 'pcz-particle', ['main']);
    return new GpuPmctsKernels(device, pipelines, main);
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
    await runKernel(this.device, this.#pipelines.finish_expansion, 1, [particles, 1, MOVE_LIST_WORDS, 0], [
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
    await runKernel(this.device, this.#pipelines.encode_planes, particles * 8, [particles, 0, 0, 0], [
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
      [LC0_BINDINGS.policyTable, b.policyTable],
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
