/**
 * G12 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.2): descent without virtual loss
 *
 * One-walk rounds over real BatchedMcts trees (6 roots × 4 budgets × 2 batch sizes used to grow them), each queried under the
 * three Milestone 2 option sets. Every step must be EXACT (or an admissible NEAR_TIE), and its (localIndex, moveKey) must be
 * bit-identical to Milestone 2's GpuSelector on serializeTree of the same tree at that node, whose parentVisits must equal the
 * oracle's n′. Mutant D7 (child index off by one) must FAIL.
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';
import { GpuDescender } from '../../src/gpu/descend.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { uploadSnapshot } from '../../src/gpu/upload.js';
import type { ExpandedNode } from '../../src/mcts/node.js';
import { describe as describeNode } from '../../src/mcts/report.js';
import { DescentStats, analyzeStep } from '../helpers/descent-reference.js';
import { grownTree } from '../helpers/descent-trees.js';
import { DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { arenaFor, checkedRound, expectClean, mutantDescender, mutantFailed, type CheckedRound } from './descent-harness.js';
import { useGpu, writeReport } from './harness.js';
import { QUERY_OPTIONS } from './trees.js';

const gpu = useGpu();
const GROW: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };
const BUDGETS = [1, 10, 100, 800];

async function trees(): Promise<{ name: string; root: ExpandedNode }[]> {
  const out: { name: string; root: ExpandedNode }[] = [];
  for (const [rootName, state] of DESCENT_ROOTS) {
    for (const budget of BUDGETS) {
      for (const batch of [1, 16]) out.push({ name: `${rootName} N${budget} grownB${batch}`, root: await grownTree(state, GROW, budget, batch) });
    }
  }
  return out;
}

describe('G12 descent without virtual loss', () => {
  it('every step equals the oracle and Milestone 2 GpuSelector on the same node', async () => {
    const ctx = gpu.ctx();
    const descender = await GpuDescender.create(ctx.device);
    const stats = new DescentStats();
    let m2Compared = 0;
    for (const { name, root } of await trees()) {
      for (const [optionName, options] of QUERY_OPTIONS) {
        const label = `${name} ${optionName}`;
        const setup = await arenaFor(ctx.device, root, options, 1);
        try {
          const result = await checkedRound(descender, setup, options, 1);
          expectClean(result, label);
          stats.add(result.check, result.round, label);
          expect(result.round.records).toHaveLength(1);

          // Milestone 2 GpuSelector on the breadth-first snapshot, at every node of the walk
          const snap = serializeTree(describeNode(root));
          const snapshot = await uploadSnapshot(ctx.device, snap);
          try {
            const record = result.round.records[0]!;
            let node: ExpandedNode = root;
            const bfs: number[] = [];
            const steps: { local: number; key: number; n: number }[] = [];
            for (let t = 0; t < record.pathLength; t++) {
              const slot = result.round.paths[record.pathStart + t]!;
              const local = slot - setup.mirror.edgeStart(setup.mirror.nodeIndex(node)!);
              bfs.push(snap.nodeIndexOfHistory.get(node.state.history().join(' '))!);
              steps.push({ local, key: new DataView(setup.mirror.bytes().edges.buffer).getUint32(slot * 20 + 16, true), n: analyzeStep(node.edges, new Map(), options, setup.selection).n });
              const child = node.edges[local]!.child;
              if (child !== null && child.kind === 'expanded') node = child;
            }
            const m2 = await ctx.selector.select(snapshot, setup.tables, bfs);
            m2.results.forEach((r, t) => {
              expect({ local: r.localIndex, key: r.moveKey, n: r.parentVisits, status: r.status }, `${label} step ${t}`).toEqual({ ...steps[t], status: 0 });
              m2Compared++;
            });
          } finally {
            snapshot.destroy();
          }
        } finally {
          setup.destroy();
        }
      }
    }
    await writeReport('g12', { stats: stats.summary(), m2Compared });
    expect(stats.failures).toEqual([]);
    expect(stats.counts.FAIL).toBe(0);
    expect(stats.counts.steps).toBeGreaterThan(200);
    expect(m2Compared).toBe(stats.counts.steps);
    expect(stats.maxRatio.score).toBeLessThanOrEqual(1);
  });

  it('mutant D7 (child index off by one) fails', async () => {
    const ctx = gpu.ctx();
    const mutant = await mutantDescender(ctx.device, 'D7');
    let failed = 0;
    for (const { name, root } of (await trees()).filter((t) => t.name.includes('N100') || t.name.includes('N800'))) {
      const options = QUERY_OPTIONS[0]![1];
      const setup = await arenaFor(ctx.device, root, options, 1);
      let result: CheckedRound | Error;
      try {
        result = await checkedRound(mutant, setup, options, 1);
      } catch (error) {
        result = error as Error;
      } finally {
        setup.destroy();
      }
      if (mutantFailed(result)) failed++;
      void name;
    }
    await writeReport('g12-mutants', { D7: { failedCases: failed } });
    expect(failed).toBeGreaterThan(0);
  });
});
