import { selectPuctAction, type PuctOptions, type TreeView } from '../../src/index.js';
import { acquireSelectionDevice, type GpuLike } from '../../src/gpu/device.js';
import { NODE, NODE_KIND_EXPANDED } from '../../src/gpu/layout.js';
import { GpuSelector } from '../../src/gpu/select.js';
import { SELECT_STATUS } from '../../src/gpu/select.wgsl.js';
import { nodeActionEdges, readNodeField, serializeTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, uploadSnapshot } from '../../src/gpu/upload.js';

export interface GpuCheckSummary {
  /** Expanded nodes, one selection request each */
  readonly requests: number;
  /** Requests where the GPU picked the CPU oracle's edge (Stage 1 selectPuctAction on the f64 statistics) */
  readonly matches: number;
  /** Requests where it picked another edge; under the spec's §7 rule this can still be an admissible float32 near-tie */
  readonly mismatches: number;
  /** Requests whose status was not OK */
  readonly failed: number;
  readonly serializeMs: number;
  readonly gpuMs: number;
}

// One selector per worker, created on first use; cleared after a failure, so the next check tries again
let selector: Promise<GpuSelector> | null = null;

/** The selector for this browser context's WebGPU device, separate from ONNX Runtime's */
export function browserSelector(): Promise<GpuSelector> {
  if (selector === null) {
    const created = (async () => {
      const { device } = await acquireSelectionDevice((navigator as unknown as { gpu?: GpuLike }).gpu as GpuLike, { powerPreference: 'high-performance' });
      return GpuSelector.create(device);
    })();
    created.catch(() => {
      if (selector === created) selector = null;
    });
    selector = created;
  }
  return selector;
}

/**
 * Runs the batched WebGPU selection kernel once over every expanded node of a finished search tree and compares each pick
 * with the CPU's. It reads the tree only, so the search result is unaffected
 */
export async function checkGpuSelection(gpu: GpuSelector, tree: TreeView, puct: PuctOptions): Promise<GpuCheckSummary> {
  const t0 = performance.now();
  const indexed = serializeTree(tree);
  const tables = buildSelectionTables(puct, indexed.maxVisitSum + 1);
  const nodes: number[] = [];
  for (let i = 0; i < indexed.nodeCount; i++) {
    if (readNodeField(indexed, i, NODE.kind) === NODE_KIND_EXPANDED) nodes.push(i);
  }
  const t1 = performance.now();
  const snapshot = await uploadSnapshot(gpu.device, indexed);
  try {
    const gpuTables = await uploadSelectionTables(gpu.device, tables);
    try {
      const { results } = await gpu.select(snapshot, gpuTables, nodes);
      const t2 = performance.now();
      let matches = 0;
      let mismatches = 0;
      let failed = 0;
      results.forEach((result, r) => {
        if (result.status !== SELECT_STATUS.OK) failed++;
        else if (result.localIndex === selectPuctAction(nodeActionEdges(indexed, nodes[r]!), tables.options).index) matches++;
        else mismatches++;
      });
      return { requests: nodes.length, matches, mismatches, failed, serializeMs: t1 - t0, gpuMs: t2 - t1 };
    } finally {
      gpuTables.destroy();
    }
  } finally {
    snapshot.destroy();
  }
}

export function describeGpuCheck(summary: GpuCheckSummary): string {
  const { requests, matches, mismatches, failed, serializeMs, gpuMs } = summary;
  const extra = [mismatches > 0 ? `${mismatches} differ (possible f32 near-ties)` : '', failed > 0 ? `${failed} failed` : ''].filter(Boolean).join(', ');
  return `GPU selection check: ${matches}/${requests} nodes match the CPU${extra ? `, ${extra}` : ''} · serialize ${serializeMs.toFixed(1)} ms, upload + select ${gpuMs.toFixed(1)} ms`;
}
