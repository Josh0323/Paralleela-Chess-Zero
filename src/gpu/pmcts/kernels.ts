// Host side of the GPU PMCTS kernels: compiled once, dispatched on caller-owned buffers
// Ethan's Phase B particle-selection kernel (src/gpu/particle-select.wgsl.ts) is compiled as it is and reads the same tree

import { PMCTS_ETA } from '../../pmcts/config.js';
import { BUFFER_USAGE, withErrorScopes, type GpuBufferLike, type GpuComputePipelineLike } from '../device.js';
import { LC0_BINDINGS } from '../chess/lc0.wgsl.js';
import { MOVE_LIST_WORDS } from '../chess/layout.js';
import { compileKernels, type GpuChessRules } from '../chess/rules.js';
import { RULES_BINDINGS } from '../chess/rules.wgsl.js';
import { PARTICLE_BINDINGS, PARTICLE_WGSL, PARTICLE_WORKGROUP_SIZE } from '../particle-select.wgsl.js';
import { PMCTS_BINDINGS, PMCTS_WGSL } from './pmcts.wgsl.js';

const ENTRY_POINTS = [
  'refresh_policies',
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

/** The GPU tree's buffers; see layout.ts */
export interface GpuPmctsTree {
  readonly nodes: GpuBufferLike;
  readonly child: GpuBufferLike;
  readonly thresh: GpuBufferLike;
  readonly stats: GpuBufferLike;
  readonly edges: GpuBufferLike;
}

/** Every buffer one search iteration touches */
export interface GpuPmctsBuffers extends GpuPmctsTree {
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

export const f32Bits = (x: number): number => new Uint32Array(Float32Array.of(x).buffer)[0]!;

export class GpuPmctsKernels {
  readonly rules: GpuChessRules;
  readonly #pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>;
  readonly #select: GpuComputePipelineLike;

  private constructor(rules: GpuChessRules, pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>, select: GpuComputePipelineLike) {
    this.rules = rules;
    this.#pipelines = pipelines;
    this.#select = select;
  }

  static async create(rules: GpuChessRules): Promise<GpuPmctsKernels> {
    const pipelines = await compileKernels(rules.device, PMCTS_WGSL, 'pcz-pmcts', ENTRY_POINTS);
    const { main } = await compileKernels(rules.device, PARTICLE_WGSL, 'pcz-particle', ['main']);
    return new GpuPmctsKernels(rules, pipelines, main);
  }

  /** New log π_i, thresholds and log q̂ for the count nodes listed in nodeList */
  async refreshPolicies(tree: GpuPmctsTree, nodeList: GpuBufferLike, count: number, eta = PMCTS_ETA): Promise<void> {
    await this.rules.dispatch(this.#pipelines.refresh_policies, count, [count, 0, 0, f32Bits(eta)], [
      [PMCTS_BINDINGS.treeNodes, tree.nodes],
      [PMCTS_BINDINGS.treeChild, tree.child],
      [PMCTS_BINDINGS.treeThresh, tree.thresh],
      [PMCTS_BINDINGS.stats, tree.stats],
      [PMCTS_BINDINGS.edgeData, tree.edges],
      [PMCTS_BINDINGS.nodeList, nodeList],
    ]);
  }

  async refreshFlagged(b: GpuPmctsBuffers, nodeCapacity: number, eta: number): Promise<void> {
    await this.rules.dispatch(this.#pipelines.refresh_flagged, nodeCapacity, [0, 0, 0, f32Bits(eta)], [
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
    const device = this.rules.device;
    await withErrorScopes(device, 'particle selection', () => {
      const bindGroup = device.createBindGroup({
        layout: this.#select.getBindGroupLayout(0),
        entries: [
          { binding: PARTICLE_BINDINGS.nodes, resource: { buffer: b.nodes } },
          { binding: PARTICLE_BINDINGS.child, resource: { buffer: b.child } },
          { binding: PARTICLE_BINDINGS.thresh, resource: { buffer: b.thresh } },
          { binding: PARTICLE_BINDINGS.paths, resource: { buffer: b.paths } },
          { binding: PARTICLE_BINDINGS.ends, resource: { buffer: b.ends } },
          { binding: PARTICLE_BINDINGS.params, resource: { buffer: b.selectParams } },
        ],
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.#select);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(particles / PARTICLE_WORKGROUP_SIZE));
      pass.end();
      device.queue.submit([encoder.finish()]);
    });
  }

  async prepareBatch(b: GpuPmctsBuffers, particles: number): Promise<void> {
    await this.rules.dispatch(this.#pipelines.prepare_batch, 1, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.selEnds, b.ends],
      [PMCTS_BINDINGS.selPaths, b.paths],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [PMCTS_BINDINGS.batch, b.batch],
      [PMCTS_BINDINGS.treeChild, b.child],
    ]);
  }

  async expand(b: GpuPmctsBuffers, particles: number): Promise<void> {
    await this.rules.dispatch(this.#pipelines.make_children, particles, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.batch, b.batch],
      [RULES_BINDINGS.positions, b.positions],
      [PMCTS_BINDINGS.edgeData, b.edges],
      [RULES_BINDINGS.children, b.staging],
    ]);
    await this.rules.dispatch(this.#pipelines.place_children, particles, [particles, 0, 0, 0], [
      [PMCTS_BINDINGS.batch, b.batch],
      [RULES_BINDINGS.positions, b.staging],
      [RULES_BINDINGS.children, b.positions],
    ]);
    await this.rules.dispatch(this.#pipelines.finish_expansion, 1, [particles, 1, MOVE_LIST_WORDS, 0], [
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
    await this.rules.dispatch(this.#pipelines.encode_planes, particles * 8, [particles, 0, 0, 0], [
      [RULES_BINDINGS.positions, b.positions],
      [LC0_BINDINGS.targets, b.targets],
      [LC0_BINDINGS.planes, b.planes],
    ]);
  }

  async fakeNetwork(planes: GpuBufferLike, batch: number, logits: GpuBufferLike, wdl: GpuBufferLike): Promise<void> {
    await this.rules.dispatch(this.#pipelines.fake_network, batch, [batch, 0, 0, 0], [
      [LC0_BINDINGS.planes, planes],
      [PMCTS_BINDINGS.fakeLogits, logits],
      [PMCTS_BINDINGS.fakeWdl, wdl],
    ]);
  }

  async applyEvaluations(b: GpuPmctsBuffers, particles: number, logits: GpuBufferLike, wdl: GpuBufferLike, temperature: number): Promise<void> {
    await this.rules.dispatch(this.#pipelines.apply_evaluations, particles, [particles, 0, 0, f32Bits(temperature)], [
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

  async reweightAndBackup(b: GpuPmctsBuffers, particles: number, nodeCapacity: number, eta: number): Promise<void> {
    await this.rules.dispatch(this.#pipelines.reweight_dedup, 1, [particles, 0, 0, f32Bits(eta)], [
      [PMCTS_BINDINGS.batch, b.batch],
      [PMCTS_BINDINGS.selEnds, b.ends],
      [PMCTS_BINDINGS.treeNodes, b.nodes],
      [PMCTS_BINDINGS.treeChild, b.child],
      [PMCTS_BINDINGS.stats, b.stats],
      [PMCTS_BINDINGS.edgeData, b.edges],
    ]);
    await this.rules.dispatch(this.#pipelines.backup, nodeCapacity, [particles, 0, 0, 0], [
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
    return this.rules.createBuffer(32, 'pcz-pmcts-select-params', BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
  }
}
