/**
 * G6 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): results do not depend on batch size, order, duplication, or invalid neighbours
 *
 * Baseline: every node of an 800-simulation tree selected in its own single-request dispatch
 * Then batches of 1, 255, 256, 257, 65535, 65536 and 200000 seeded requests (shuffled, with duplicates, and with invalid indices
 * mixed in) must give each node a result bit-identical to its baseline; 200000 needs a 2D grid
 */

import { afterAll, describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, createRng, type PuctOptions } from '../../src/index.js';
import { NONE } from '../../src/gpu/layout.js';
import type { GpuSelectionResult } from '../../src/gpu/select.js';
import { uploadSelectionTables, uploadSnapshot } from '../../src/gpu/upload.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { ADAPTER, compareRun, expectNoFailures, tablesFor, useGpu, writeReport } from './harness.js';
import { largeTree } from './trees.js';

const gpu = useGpu();
const record: { size: number; dispatches: unknown }[] = [];
afterAll(() => writeReport('g06', { batches: record }));

const OPTIONS: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };
const SIZES = [1, 255, 256, 257, 65535, 65536, 200_000];

describe(`G6 batch independence on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('gives every node the same result in every batch as in its own single-request dispatch', async () => {
    const { device, selector } = gpu.ctx();
    const { tree } = (await largeTree())[0]!;
    const tables = tablesFor(tree, OPTIONS);
    const snapshot = await uploadSnapshot(device, tree);
    const gpuTables = await uploadSelectionTables(device, tables);
    try {
      const baseline: GpuSelectionResult[] = [];
      for (let node = 0; node < tree.nodeCount; node++) baseline.push((await selector.select(snapshot, gpuTables, [node])).results[0]!);
      // The baseline itself matches the oracle
      const stats = new EquivalenceStats();
      compareRun(tree, { tables, nodes: [...baseline.keys()], batch: { results: baseline, diagnostics: null, diagStride: 0, dispatches: [] } }, stats);
      expectNoFailures(stats, 'single-request baseline');

      const rng = createRng(606);
      const invalid = [tree.nodeCount, tree.nodeCount + 1, NONE, 2 ** 31];
      for (const size of SIZES) {
        const nodes = Array.from({ length: size }, () => (rng() < 0.02 ? invalid[Math.floor(rng() * invalid.length)]! : Math.floor(rng() * tree.nodeCount)));
        const batch = await selector.select(snapshot, gpuTables, nodes);
        record.push({ size, dispatches: batch.dispatches });
        if (size > 65535) expect(batch.dispatches[0]!.gridHeight).toBeGreaterThan(1);
        let mismatches = 0;
        nodes.forEach((node, r) => {
          const expected = node < tree.nodeCount ? baseline[node]! : { status: 1, localIndex: NONE, edgeSlot: NONE, child: NONE, parentVisits: 0, moveKey: NONE };
          const got = batch.results[r]!;
          if (JSON.stringify(got) !== JSON.stringify(expected)) {
            mismatches++;
            if (mismatches < 5) expect({ size, r, node, got }).toEqual({ size, r, node, got: expected });
          }
        });
        expect(mismatches, `batch of ${size}`).toBe(0);
      }
    } finally {
      snapshot.destroy();
      gpuTables.destroy();
    }
  });
});
