/**
 * G17 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §17.8): numerical ambiguity resolution on real hardware (Revision 1)
 *
 * (a) Exact ties: a zero-value evaluator (every W stays 0) on all six roots, so equal real scores are everywhere.
 * (b) Near-ties: every G16 configuration that diverged before Revision 1 on either adapter.
 * (c) Unambiguous selections: the first walk of every fresh root (n′ = 0, flags 0), and a clear-winner root, must not stop AMBIGUOUS.
 * (d) Ambiguity with virtual loss present, (e) after a terminal restart, (f) at least two resolutions within one walk.
 * Every search must equal BatchedMcts (describe, calls, traces, simulations), be STRICT with zero FAIL (Lemma A is asserted per
 * step by the round checker), and need at most 1 + terminal events + resolutions rounds per batch.
 * Mutants A1–A4 must each fail on this workload.
 */

import { describe, expect, it } from 'vitest';

import type { ChessState, Evaluation, Evaluator } from '../../src/index.js';
import { DESCEND_STATUS } from '../../src/gpu/descend.wgsl.js';
import { GpuBatchedMcts } from '../../src/gpu/gpu-batched.js';
import { mutantSource, type DescentMutant } from '../helpers/descent-mutants.js';
import { DESCENT_PUCTS, DESCENT_ROOTS, descentGrid, recordingEvaluator, type DescentConfig, type RecordingEvaluator } from '../helpers/descent-workloads.js';
import { wdlFromValue } from '../helpers/mcts.js';
import { syntheticEvaluator } from '../helpers/timing-evaluator.js';
import { runCpuSearch, runGpuSearch, type GpuSearchRun } from './descent-harness.js';
import { useGpu, writeReport } from './harness.js';

const gpu = useGpu();

/** The synthetic priors with every value 0 (draws), so W = 0 everywhere and exact real ties abound */
function zeroValueEvaluator(): RecordingEvaluator {
  const inner: Evaluator = syntheticEvaluator();
  return recordingEvaluator({
    async evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]> {
      return (await inner.evaluate(states)).map((e) => ({ priors: e.priors, wdl: wdlFromValue(0) }));
    },
    async dispose() {},
  });
}

const PMCTS = DESCENT_PUCTS[0]![1];
const exactTieConfigs = (): DescentConfig[] =>
  DESCENT_ROOTS.flatMap(([name, root]) => [
    ...[1, 16, 64].map((batchSize) => ({ key: `${name}|B${batchSize}|N100|pmcts-v4|zero-value`, root, puct: PMCTS, batchSize, nodes: 100 })),
    { key: `${name}|B16|N800|pmcts-v4|zero-value`, root, puct: PMCTS, batchSize: 16, nodes: 800 },
  ]);

/** Every configuration that failed G16 before Revision 1 on the RTX 5060 or the Intel iGPU (Phase A report §11) */
const PREVIOUSLY_DIVERGENT = new Set([
  'start|B64|N800|pmcts-v4',
  'start|B64|N800|c1',
  'middlegame|B1|N800|pmcts-v4',
  'middlegame|B16|N800|pmcts-v4',
  'middlegame|B1|N800|c1',
  'mate-in-one-white|B16|N100|pmcts-v4',
  'mate-in-one-white|B16|N800|pmcts-v4',
  'mate-in-one-white|B16|N100|c1',
  'mate-in-one-white|B16|N800|c1',
  ...['B1', 'B16', 'B64'].flatMap((b) => ['N100', 'N800'].flatMap((n) => ['pmcts-v4', 'c1'].map((p) => `fifty-move-one-ply|${b}|${n}|${p}`))),
]);
const nearTieConfigs = (): DescentConfig[] => descentGrid().filter((c) => PREVIOUSLY_DIVERGENT.has(c.key));

const isZero = (c: DescentConfig) => c.key.endsWith('zero-value');

function verdict(run: GpuSearchRun | Error, cpu: Awaited<ReturnType<typeof runCpuSearch>>) {
  if (run instanceof Error) return { pass: false, why: `error ${run.message.slice(0, 120)}` };
  const checks = {
    strict: run.strict,
    noFailures: run.stats.failures.length === 0 && run.stats.counts.FAIL === 0,
    describe: JSON.stringify(run.view) === JSON.stringify(cpu.view),
    calls: JSON.stringify(run.calls) === JSON.stringify(cpu.calls),
    traces: JSON.stringify(run.traces) === JSON.stringify(cpu.traces),
    simulations: run.simulations === cpu.simulations,
    roundBound: run.roundBoundViolations.length === 0,
  };
  const bad = Object.entries(checks).filter(([, ok]) => !ok).map(([k]) => k);
  return { pass: bad.length === 0, why: bad.join(', ') };
}

async function runPair(device: Parameters<typeof runGpuSearch>[0], config: DescentConfig, kernelSource?: string) {
  const cpu = await runCpuSearch(config, isZero(config) ? zeroValueEvaluator() : recordingEvaluator());
  let run: GpuSearchRun | Error;
  try {
    run = await runGpuSearch(device, config, kernelSource === undefined ? {} : { kernelSource }, isZero(config) ? zeroValueEvaluator() : recordingEvaluator());
  } catch (error) {
    run = error as Error;
  }
  return { cpu, run, verdict: verdict(run, cpu) };
}

/** (c): the first round of a fresh search, and the round after a clear winner exists, must not stop AMBIGUOUS */
async function unambiguousCases(device: Parameters<typeof runGpuSearch>[0], kernelSource?: string): Promise<string[]> {
  const problems: string[] = [];
  for (const [name, root] of DESCENT_ROOTS) {
    let first = true;
    const search = await GpuBatchedMcts.create(root, syntheticEvaluator(), { puct: PMCTS, batchSize: 1 }, { device }, {
      ...(kernelSource === undefined ? {} : { kernelSource }),
      afterRound: (_info, round) => {
        if (first && round.status.code === DESCEND_STATUS.AMBIGUOUS) problems.push(`${name}: AMBIGUOUS at the first walk of a fresh root (n′ = 0, flags 0)`);
        first = false;
      },
    });
    try {
      await search.runBatch();
    } catch (error) {
      problems.push(`${name}: ${(error as Error).message.slice(0, 120)}`);
    } finally {
      search.dispose();
    }
  }
  // Clear winner: mate-in-one-black after its mate d8h4 has been found and backed up (q = 1 against q ≤ 0 elsewhere)
  const mateRoot = DESCENT_ROOTS.find(([n]) => n === 'mate-in-one-black')![1];
  const priors = (state: ChessState) => new Map(state.legalMoveIds().map((m) => [m, m === 'd8h4' ? 0.99 : 0.01 / (state.legalMoveIds().length - 1)]));
  const clear: Evaluator = {
    async evaluate(states) {
      return states.map((s) => ({ priors: priors(s), wdl: wdlFromValue(0) }));
    },
    async dispose() {},
  };
  let rounds = 0;
  const search = await GpuBatchedMcts.create(mateRoot, clear, { puct: PMCTS, batchSize: 1 }, { device }, {
    ...(kernelSource === undefined ? {} : { kernelSource }),
    afterRound: (_info, round) => {
      rounds++;
      if (rounds >= 2 && round.status.code === DESCEND_STATUS.AMBIGUOUS) problems.push(`clear winner: AMBIGUOUS at round ${rounds}`);
    },
  });
  try {
    for (let i = 0; i < 5; i++) await search.runBatch();
  } catch (error) {
    problems.push(`clear winner: ${(error as Error).message.slice(0, 120)}`);
  } finally {
    search.dispose();
  }
  return problems;
}

describe('G17 numerical ambiguity resolution', () => {
  it('exact ties, near-ties, virtual loss, restarts and repeated resolutions: every search equals BatchedMcts', async () => {
    const ctx = gpu.ctx();
    const results: Record<string, unknown>[] = [];
    const failed: string[] = [];
    const totals = { searches: 0, steps: 0, ambiguousStops: 0, ambiguityResolutions: 0, forcedPrefixRounds: 0, rounds: 0, resolutionsAfterRestart: 0, ambiguityIgnoredAfterTruncation: 0, maxResolutionsPerWalk: 0, withVirtualLoss: 0 };
    for (const config of [...exactTieConfigs(), ...nearTieConfigs()]) {
      const { run, verdict: v } = await runPair(ctx.device, config);
      if (!v.pass) failed.push(`${config.key}: ${v.why}`);
      if (!(run instanceof Error)) {
        const c = run.search.protocolCounts;
        totals.searches++;
        totals.steps += run.stats.counts.steps;
        totals.ambiguousStops += run.stats.ambiguousStops;
        totals.ambiguityResolutions += c.ambiguityResolutions;
        totals.forcedPrefixRounds += c.forcedPrefixRounds;
        totals.rounds += c.rounds;
        totals.resolutionsAfterRestart += c.resolutionsAfterRestart;
        totals.ambiguityIgnoredAfterTruncation += c.ambiguityIgnoredAfterTruncation;
        totals.maxResolutionsPerWalk = Math.max(totals.maxResolutionsPerWalk, c.maxResolutionsPerWalk);
        totals.withVirtualLoss += run.ambiguityWithVirtualLoss;
        results.push({ config: config.key, pass: v.pass, why: v.why, steps: run.stats.counts.steps, ...c, minBoundRatio: run.stats.minBoundRatio });
      }
    }
    const unambiguous = await unambiguousCases(ctx.device);
    await writeReport('g17', { totals, failed, unambiguous, results });
    expect(failed).toEqual([]);
    expect(unambiguous).toEqual([]);
    expect(totals.ambiguityResolutions).toBeGreaterThan(0);
    expect(totals.withVirtualLoss).toBeGreaterThan(0);
    expect(totals.resolutionsAfterRestart).toBeGreaterThan(0);
    expect(totals.maxResolutionsPerWalk).toBeGreaterThanOrEqual(2);
  });

  it.each(['A1', 'A2', 'A3', 'A4'] as const)('mutant %s fails', async (name: DescentMutant) => {
    const ctx = gpu.ctx();
    const source = mutantSource(name);
    let failedCases = 0;
    let cases = 0;
    const configs = name === 'A3' ? [] : [...exactTieConfigs().filter((c) => c.nodes === 100), ...nearTieConfigs()];
    for (const config of configs) {
      cases++;
      const { verdict: v } = await runPair(ctx.device, config, source);
      if (!v.pass) failedCases++;
    }
    const unambiguous = await unambiguousCases(ctx.device, source);
    await writeReport(`g17-mutant-${name}`, { failedCases, cases, unambiguousProblems: unambiguous.length });
    expect(failedCases + unambiguous.length).toBeGreaterThan(0);
  });
});
