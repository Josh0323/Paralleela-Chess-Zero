// Host side of the GPU PMCTS kernels: compiled once, dispatched through GpuChessRules on caller-owned buffers

import { PMCTS_ETA } from '../../pmcts/config.js';
import type { GpuBufferLike, GpuComputePipelineLike } from '../device.js';
import { compileKernels, type GpuChessRules } from '../chess/rules.js';
import { PMCTS_BINDINGS, PMCTS_WGSL } from './pmcts.wgsl.js';

const ENTRY_POINTS = ['refresh_policies'] as const;
type EntryPoint = (typeof ENTRY_POINTS)[number];

/** The GPU tree's buffers; see layout.ts */
export interface GpuPmctsTree {
  readonly nodes: GpuBufferLike;
  readonly child: GpuBufferLike;
  readonly thresh: GpuBufferLike;
  readonly stats: GpuBufferLike;
  readonly edges: GpuBufferLike;
}

const f32Bits = (x: number): number => new Uint32Array(Float32Array.of(x).buffer)[0]!;

export class GpuPmctsKernels {
  readonly rules: GpuChessRules;
  readonly #pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>;

  private constructor(rules: GpuChessRules, pipelines: Readonly<Record<EntryPoint, GpuComputePipelineLike>>) {
    this.rules = rules;
    this.#pipelines = pipelines;
  }

  static async create(rules: GpuChessRules): Promise<GpuPmctsKernels> {
    return new GpuPmctsKernels(rules, await compileKernels(rules.device, PMCTS_WGSL, 'pcz-pmcts', ENTRY_POINTS));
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
}
