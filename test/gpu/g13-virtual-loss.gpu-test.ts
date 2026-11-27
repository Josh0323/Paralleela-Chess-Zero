/**
 * G13 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.2): virtual loss and collisions
 *
 * Rounds of want ∈ {2, 16, 64} over real BatchedMcts trees, from a clean virtual-loss state and from a mid-batch state
 * (the virtual losses of a reference partial gather, as after a terminal restart). Per walk, every step must be EXACT or an
 * admissible NEAR_TIE under τ′, the stop must be the one the CPU semantics require (collision at the same walk index), the vl
 * buffer after the round must equal the CPU virtual map, and every diagnosed error ratio must be ≤ 1.
 * Mutants D1, D2, D3, D4, D5 and D8 must each FAIL somewhere in this workload.
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';
import { GpuDescender } from '../../src/gpu/descend.js';
import { DESCEND_STATUS } from '../../src/gpu/descend.wgsl.js';
import type { ExpandedNode, TreeEdge } from '../../src/mcts/node.js';
import type { DescentMutant } from '../helpers/descent-mutants.js';
import { DescentStats, referenceRound } from '../helpers/descent-reference.js';
import { grownTree } from '../helpers/descent-trees.js';
import { DESCENT_PUCTS, DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { arenaFor, checkedRound, expectClean, mutantDescender, mutantFailed, setVirtual, type CheckedRound } from './descent-harness.js';
import { useGpu, writeReport } from './harness.js';

const gpu = useGpu();
const GROW: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

interface Case {
  readonly name: string;
  readonly root: ExpandedNode;
  readonly options: PuctOptions;
  readonly want: number;
  /** Virtual losses already present when the round starts */
  readonly virtual: ReadonlyMap<TreeEdge, number>;
}

async function cases(): Promise<Case[]> {
  const out: Case[] = [];
  for (const [rootName, state] of DESCENT_ROOTS) {
    for (const budget of [1, 10, 100, 800]) {
      const root = await grownTree(state, GROW, budget, 16);
      for (const [optionName, options] of DESCENT_PUCTS) {
        for (const want of [2, 16, 64]) {
          out.push({ name: `${rootName} N${budget} ${optionName} want${want} clean`, root, options, want, virtual: new Map() });
          // Mid-batch: the virtual losses of the first walks of a reference gather, then the rest of the batch on the GPU
          const prefix = referenceRound(root, new Map(), Math.max(1, Math.floor(want / 2)), options);
          const virtual = new Map<TreeEdge, number>();
          for (const r of prefix.records) if (r.kind === 'LEAF') for (const e of r.edges) virtual.set(e, (virtual.get(e) ?? 0) + 1);
          if (virtual.size > 0) out.push({ name: `${rootName} N${budget} ${optionName} want${want} mid-batch`, root, options, want: want - prefix.records.length || 1, virtual });
        }
      }
    }
  }
  return out;
}

async function runCase(descender: GpuDescender, device: Parameters<typeof arenaFor>[0], c: Case): Promise<CheckedRound> {
  const setup = await arenaFor(device, c.root, c.options, c.want + [...c.virtual.values()].reduce((a, b) => a + b, 0));
  try {
    await setVirtual(setup, c.virtual);
    return await checkedRound(descender, setup, c.options, c.want, c.virtual);
  } finally {
    setup.destroy();
  }
}

describe('G13 virtual loss and collisions', () => {
  it('every walk matches the CPU semantics under τ′, including collisions and mid-batch states', async () => {
    const ctx = gpu.ctx();
    const descender = await GpuDescender.create(ctx.device);
    const stats = new DescentStats();
    const stops = { FULL: 0, COLLISION: 0, TERMINAL_CHILD: 0 };
    let maxRoundMs = 0;
    let midBatch = 0;
    for (const c of await cases()) {
      const t0 = performance.now();
      const result = await runCase(descender, ctx.device, c);
      maxRoundMs = Math.max(maxRoundMs, performance.now() - t0);
      expectClean(result, c.name);
      stats.add(result.check, result.round, c.name);
      if (result.round.status.code === DESCEND_STATUS.FULL) stops.FULL++;
      if (result.round.status.code === DESCEND_STATUS.COLLISION) stops.COLLISION++;
      if (result.round.status.code === DESCEND_STATUS.TERMINAL_CHILD) stops.TERMINAL_CHILD++;
      if (c.virtual.size > 0) midBatch++;
    }
    await writeReport('g13', { stats: stats.summary(), stops, midBatchCases: midBatch, maxRoundMsIncludingSetup: maxRoundMs });
    expect(stats.failures).toEqual([]);
    expect(stats.counts.FAIL).toBe(0);
    expect(stats.maxRatio.q).toBeLessThanOrEqual(1);
    expect(stats.maxRatio.u).toBeLessThanOrEqual(1);
    expect(stats.maxRatio.score).toBeLessThanOrEqual(1);
    // The workload must actually exercise collisions, terminal stops and mid-batch virtual losses
    expect(stops.COLLISION).toBeGreaterThan(0);
    expect(stops.TERMINAL_CHILD).toBeGreaterThan(0);
    expect(midBatch).toBeGreaterThan(0);
  });

  it.each(['D1', 'D2', 'D3', 'D4', 'D5', 'D8'] as const)('mutant %s fails', async (name: DescentMutant) => {
    const ctx = gpu.ctx();
    const mutant = await mutantDescender(ctx.device, name);
    let failed = 0;
    let total = 0;
    for (const c of await cases()) {
      let result: CheckedRound | Error;
      try {
        result = await runCase(mutant, ctx.device, c);
      } catch (error) {
        result = error as Error;
      }
      total++;
      if (mutantFailed(result)) failed++;
    }
    await writeReport(`g13-mutant-${name}`, { failedCases: failed, cases: total });
    expect(failed).toBeGreaterThan(0);
  });
});
