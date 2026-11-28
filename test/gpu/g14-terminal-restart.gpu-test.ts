/**
 * G14 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.2): terminal handling and restart
 *
 * GpuBatchedMcts against BatchedMcts on the roots whose searches are dominated by terminals: mate-in-one-black and mate-in-one-white
 * (terminal-child revisits) and fifty-move-one-ply (new terminal leaves), B ∈ {1, 16, 64}, nodes ∈ {100, 800}, both PUCT options.
 * After EVERY batch the tree must equal BatchedMcts's, so terminal commits happen in the same order and at the same walk indices;
 * BatchTraces and evaluator calls must be equal; every round is checked (zero FAIL); a batch needs at most 1 + (terminal events)
 * rounds; and truncations must occur at the first, a middle and the last record of a round somewhere in the workload.
 * Mutant D6 (descent continues past a terminal child) must FAIL.
 */

import { describe, expect, it } from 'vitest';

import { GpuBatchedMcts } from '../../src/gpu/gpu-batched.js';
import { mutantSource } from '../helpers/descent-mutants.js';
import type { ChessState, Evaluation, Evaluator, MoveId } from '../../src/index.js';
import { DESCENT_PUCTS, DESCENT_ROOTS, descentGrid, recordingEvaluator, type RecordingEvaluator } from '../helpers/descent-workloads.js';
import { wdlFromValue } from '../helpers/mcts.js';
import { syntheticEvaluator } from '../helpers/timing-evaluator.js';
import { runCpuSearch, runGpuSearch } from './descent-harness.js';
import { useGpu, writeReport } from './harness.js';

const gpu = useGpu();

/** The synthetic evaluator, except at the root, where the given move gets the rank-th largest of 20 distinct priors */
function rankedEvaluator(root: ChessState, move: string, rank: number): RecordingEvaluator {
  const inner: Evaluator = syntheticEvaluator();
  const rootFen = root.fen();
  return recordingEvaluator({
    async evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]> {
      const base = await inner.evaluate(states);
      return states.map((state, i) => {
        if (state.fen() !== rootFen) return base[i]!;
        const others: MoveId[] = state.legalMoveIds().filter((m) => m !== move);
        const order: MoveId[] = [...others.slice(0, rank - 1), move as MoveId, ...others.slice(rank - 1)];
        const weights = order.map((_, r) => 2 ** (order.length - r));
        const total = weights.reduce((a, b) => a + b, 0);
        return { priors: new Map(order.map((m, r) => [m, weights[r]! / total])), wdl: wdlFromValue(0) };
      });
    },
    async dispose() {},
  });
}
const ROOTS = ['mate-in-one-black', 'mate-in-one-white', 'fifty-move-one-ply'];

describe('G14 terminal handling and restart', () => {
  it('equals BatchedMcts after every batch on terminal-dominated roots', async () => {
    const ctx = gpu.ctx();
    const results: Record<string, unknown>[] = [];
    const positions = { first: 0, middle: 0, last: 0 };
    const mismatches: string[] = [];
    for (const config of descentGrid({ roots: ROOTS })) {
      const cpu = await runCpuSearch(config, undefined, true);
      const run = await runGpuSearch(ctx.device, config, {}, undefined, true);
      for (const k of ['first', 'middle', 'last'] as const) positions[k] += run.truncationPositions[k];
      const firstDiff = run.views.findIndex((v, i) => JSON.stringify(v) !== JSON.stringify(cpu.views[i]));
      const same = {
        traces: JSON.stringify(run.traces) === JSON.stringify(cpu.traces),
        calls: JSON.stringify(run.calls) === JSON.stringify(cpu.calls),
        everyBatch: firstDiff < 0 && run.views.length === cpu.views.length,
      };
      if (!same.traces || !same.calls || !same.everyBatch) mismatches.push(`${config.key}: ${JSON.stringify(same)} first differing batch ${firstDiff}`);
      results.push({ config: config.key, ...same, firstDifferingBatch: firstDiff, ...run.search.protocolCounts, strict: run.strict, divergentAcceptedSteps: run.divergentAcceptedSteps, divergentDiscardedSteps: run.divergentDiscardedSteps, fails: run.stats.counts.FAIL, steps: run.stats.counts.steps, roundBoundViolations: run.roundBoundViolations.length, divergent: run.stats.divergent.slice(0, 3) });
      expect(run.stats.failures, config.key).toEqual([]);
      expect(run.roundBoundViolations, config.key).toEqual([]);
    }
    await writeReport('g14', { searches: results.length, truncationPositions: positions, mismatches, results });
    expect(mismatches).toEqual([]);
  });

  it.each([
    ['first', 1, 16],
    ['middle', 8, 16],
    ['last', 4, 4],
  ] as const)('hand-placed terminal leaf at the %s walk of a round (mate rank %i, B = %i)', async (position, rank, batchSize) => {
    const ctx = gpu.ctx();
    // Mate-in-one-black with the mating move d8h4 given the rank-th largest root prior: on a fresh root, walk i of the first
    // round takes the edge with the (i+1)-th largest prior (virtual loss makes visited edges worse), so the new terminal leaf
    // appears at walk rank − 1
    const root = DESCENT_ROOTS.find(([name]) => name === 'mate-in-one-black')![1];
    const config = { key: `mate-in-one-black|B${batchSize}|N100|pmcts-v4|mate-rank-${rank}`, root, puct: DESCENT_PUCTS[0]![1], batchSize, nodes: 100 };
    const evaluator = () => rankedEvaluator(root, 'd8h4', rank);
    const cpu = await runCpuSearch(config, evaluator(), true);
    const run = await runGpuSearch(ctx.device, config, {}, evaluator(), true);
    await writeReport(`g14-placed-${position}`, { truncationPositions: run.truncationPositions, strict: run.strict, fails: run.stats.counts.FAIL, ...run.search.protocolCounts });
    expect(run.stats.failures).toEqual([]);
    expect(run.truncationPositions[position]).toBeGreaterThan(0);
    expect(run.traces).toEqual(cpu.traces);
    expect(run.calls).toEqual(cpu.calls);
    expect(run.views).toEqual(cpu.views);
    expect(run.strict).toBe(true);
  });

  it('mutant D6 (descent continues past a terminal child) fails', async () => {
    const ctx = gpu.ctx();
    let failed = 0;
    let total = 0;
    for (const config of descentGrid({ roots: ROOTS, nodes: [100] })) {
      total++;
      const cpu = await runCpuSearch(config);
      try {
        const search = await GpuBatchedMcts.create(config.root, recordingEvaluator(), { puct: config.puct, batchSize: config.batchSize }, { device: ctx.device }, { kernelSource: mutantSource('D6') });
        try {
          while (search.simulations < config.nodes) await search.runBatch(config.nodes - search.simulations);
          if (JSON.stringify(search.describe()) !== JSON.stringify(cpu.view)) failed++;
        } finally {
          search.dispose();
        }
      } catch {
        failed++;
      }
    }
    await writeReport('g14-mutant-D6', { failedCases: failed, cases: total });
    expect(failed).toBeGreaterThan(0);
  });
});
