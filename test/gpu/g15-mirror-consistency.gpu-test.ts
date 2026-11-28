/**
 * G15 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.2, §6): CPU tree and GPU arena consistency over whole searches
 *
 * For every 800-node search of the G16 grid (36 searches) on real hardware:
 * - before every round (after S1 or S3): the GPU nodes and edges bytes equal the CPU mirror, and every vl slot equals the CPU
 *   virtual-loss map (all zero at the first round of a batch);
 * - after every round: the nodes, edges and table buffers are byte-identical to what they were before the dispatch (the kernel
 *   wrote none of them), and the tables equal the CPU tables bit for bit;
 * - after every batch (S4): the GPU arena equals the mirror, every vl slot is zero, and the mirror encodes the CPU tree (ARENA-1).
 * The same holds when the arena starts from a tiny capacity and grows during the search.
 */

import { describe, expect, it } from 'vitest';

import { GpuBatchedMcts, gpuBatchedArena, gpuBatchedTreeAccess, type GpuBatchedMctsTestHooks } from '../../src/gpu/gpu-batched.js';
import type { SearchNode } from '../../src/mcts/node.js';
import { expectMirrorMatchesTree } from '../helpers/arena-check.js';
import { descentGrid, recordingEvaluator, type DescentConfig } from '../helpers/descent-workloads.js';
import { readBuffer } from './descent-harness.js';
import { useGpu, writeReport } from './harness.js';

const gpu = useGpu();

const same = (a: Uint8Array, b: Uint8Array) => a.byteLength === b.byteLength && a.every((x, i) => x === b[i]);

async function checkSearch(device: Parameters<typeof GpuBatchedMcts.create>[3]['device'], config: DescentConfig, initialCapacity?: { nodes: number; edges: number }) {
  const problems: string[] = [];
  let before: { nodes: Uint8Array; edges: Uint8Array; tables: Uint8Array } | null = null;
  let rounds = 0;
  let firstRoundsOfBatch = 0;
  let batchStarted = true;
  const hooks: GpuBatchedMctsTestHooks = {
    beforeRound: async (info) => {
      const back = await info.arena.readBack();
      const mirror = info.mirror.bytes();
      if (!same(back.nodes, mirror.nodes)) problems.push(`round ${rounds}: GPU nodes differ from the mirror`);
      if (!same(back.edges, mirror.edges)) problems.push(`round ${rounds}: GPU edges differ from the mirror`);
      const vl = new Uint32Array(back.vl.slice().buffer);
      for (let s = 0; s < info.mirror.edgeCount; s++) {
        const expected = info.virtual.get(info.mirror.edge(s)!) ?? 0;
        if (vl[s] !== expected) problems.push(`round ${rounds}: vl[${s}] = ${vl[s]}, CPU map ${expected}`);
        if (batchStarted && vl[s] !== 0) problems.push(`round ${rounds}: vl[${s}] = ${vl[s]} at the first round of a batch`);
      }
      if (batchStarted) firstRoundsOfBatch++;
      batchStarted = false;
      const tables = await readBuffer(info.arena.device, info.tables.buffer, info.selection.packed.byteLength);
      if (!same(tables, new Uint8Array(info.selection.packed.buffer, info.selection.packed.byteOffset, info.selection.packed.byteLength))) problems.push(`round ${rounds}: tables differ from the CPU tables`);
      before = { nodes: back.nodes, edges: back.edges, tables };
    },
    afterRound: async (info) => {
      rounds++;
      const back = await info.arena.readBack();
      const tables = await readBuffer(info.arena.device, info.tables.buffer, info.selection.packed.byteLength);
      if (before === null || !same(back.nodes, before.nodes) || !same(back.edges, before.edges) || !same(tables, before.tables)) problems.push(`round ${rounds}: the kernel changed a tree or table buffer`);
    },
  };
  const search = await GpuBatchedMcts.create(config.root, recordingEvaluator(), { puct: config.puct, batchSize: config.batchSize }, initialCapacity === undefined ? { device } : { device, initialCapacity }, hooks);
  let batches = 0;
  try {
    while (search.simulations < config.nodes) {
      await search.runBatch(config.nodes - search.simulations);
      batches++;
      batchStarted = true;
      const arena = gpuBatchedArena(search);
      const back = await arena.readBack();
      const mirror = arena.mirror.bytes();
      if (!same(back.nodes, mirror.nodes) || !same(back.edges, mirror.edges)) problems.push(`batch ${batches}: arena differs from the mirror`);
      if (!back.vl.every((b) => b === 0)) problems.push(`batch ${batches}: vl not zero after the batch`);
    }
    expectMirrorMatchesTree(gpuBatchedArena(search).mirror, gpuBatchedTreeAccess(search).root as unknown as SearchNode);
    return { problems, rounds, batches, firstRoundsOfBatch, nodeCapacity: gpuBatchedArena(search).mirror.nodeCapacity };
  } finally {
    search.dispose();
  }
}

describe('G15 CPU tree and GPU arena consistency', () => {
  it('holds at every sync point of every 800-node G16 search', async () => {
    const ctx = gpu.ctx();
    const summary: Record<string, unknown>[] = [];
    for (const config of descentGrid({ nodes: [800] })) {
      const result = await checkSearch(ctx.device, config);
      summary.push({ config: config.key, rounds: result.rounds, batches: result.batches, problems: result.problems.length });
      expect(result.problems, config.key).toEqual([]);
      expect(result.firstRoundsOfBatch, config.key).toBe(result.batches);
    }
    await writeReport('g15', { searches: summary.length, totalRounds: summary.reduce((n, s) => n + (s['rounds'] as number), 0), summary });
  });

  it('holds while the arena grows from a tiny initial capacity', async () => {
    const ctx = gpu.ctx();
    const results: Record<string, unknown>[] = [];
    for (const config of descentGrid({ nodes: [800], batches: [16, 64], roots: ['start', 'seeded-midgame'] })) {
      const result = await checkSearch(ctx.device, config, { nodes: 2, edges: 8 });
      results.push({ config: config.key, nodeCapacity: result.nodeCapacity, problems: result.problems.length });
      expect(result.problems, config.key).toEqual([]);
      expect(result.nodeCapacity, config.key).toBeGreaterThan(2);
    }
    await writeReport('g15-growth', { results });
  });
});
