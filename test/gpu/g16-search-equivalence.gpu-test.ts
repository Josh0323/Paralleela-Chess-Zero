/**
 * G16 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.4): search equivalence with BatchedMcts
 *
 * The 72-search grid: 6 roots × B ∈ {1, 16, 64} × nodes ∈ {100, 800} × {pmcts-v4, c1}, synthetic hash evaluator. Each search passes
 * only if (1) it is STRICT with zero FAIL (an admissible-divergent search FAILS, as approved), (2) describe(), the evaluator calls,
 * the BatchTraces and simulations equal BatchedMcts's, (3) the invariant checker passes (checked after every batch), (4) for B = 1
 * describe() also equals SerialMcts's, (5) G15 holds (g15-mirror-consistency.gpu-test.ts, same 800-node searches), and (6) three
 * repetitions on this adapter are bit-identical, including every round record.
 *
 * Every search is run and recorded before the assertion, so the report lists all 72 outcomes, not only the first failure.
 */

import { describe, expect, it } from 'vitest';

import { SerialMcts } from '../../src/mcts/serial.js';
import { descentGrid, recordingEvaluator } from '../helpers/descent-workloads.js';
import { runCpuSearch, runGpuSearch } from './descent-harness.js';
import { useGpu, writeReport } from './harness.js';

const gpu = useGpu();
const REPETITIONS = 3;

describe('G16 search equivalence with BatchedMcts', () => {
  it('72 searches equal BatchedMcts, are STRICT, and repeat bit-identically', async () => {
    const ctx = gpu.ctx();
    const results: Record<string, unknown>[] = [];
    const failed: string[] = [];
    const totals = { steps: 0, EXACT: 0, NEAR_TIE: 0, NEAR_TIE_AGREE: 0, NEAR_TIE_DIFFER: 0, FAIL: 0, rounds: 0 };
    for (const config of descentGrid()) {
      const cpu = await runCpuSearch(config);
      const runs = [];
      for (let r = 0; r < REPETITIONS; r++) runs.push(await runGpuSearch(ctx.device, config));
      const run = runs[0]!;
      for (const k of Object.keys(totals) as (keyof typeof totals)[]) totals[k] += run.stats.counts[k];
      let serialEqual: boolean | null = null;
      if (config.batchSize === 1) {
        const serial = await SerialMcts.create(config.root, recordingEvaluator(), { puct: config.puct });
        await serial.runSimulations(config.nodes);
        serialEqual = JSON.stringify(serial.describe()) === JSON.stringify(run.view);
      }
      const checks = {
        strict: run.strict,
        noFail: run.stats.counts.FAIL === 0 && run.stats.failures.length === 0,
        describe: JSON.stringify(run.view) === JSON.stringify(cpu.view),
        calls: JSON.stringify(run.calls) === JSON.stringify(cpu.calls),
        traces: JSON.stringify(run.traces) === JSON.stringify(cpu.traces),
        simulations: run.simulations === cpu.simulations,
        serial: serialEqual ?? true,
        deterministic: runs.every((x) => x.digest === run.digest && JSON.stringify(x.view) === JSON.stringify(run.view) && JSON.stringify(x.traces) === JSON.stringify(run.traces)),
        roundBound: run.roundBoundViolations.length === 0,
      };
      const pass = Object.values(checks).every(Boolean);
      if (!pass) failed.push(`${config.key}: ${Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k).join(', ')}`);
      results.push({
        config: config.key,
        pass,
        ...checks,
        serialChecked: serialEqual !== null,
        steps: run.stats.counts.steps,
        nearTies: run.stats.counts.NEAR_TIE,
        divergentAcceptedSteps: run.divergentAcceptedSteps,
        divergentDiscardedSteps: run.divergentDiscardedSteps,
        ...run.search.protocolCounts,
        digest: run.digest,
        firstDivergence: run.stats.divergent[0] ?? null,
      });
    }
    await writeReport('g16', { searches: results.length, passed: results.filter((r) => r['pass']).length, failed, totals, results });
    expect(results).toHaveLength(72);
    expect(failed).toEqual([]);
  });
});
