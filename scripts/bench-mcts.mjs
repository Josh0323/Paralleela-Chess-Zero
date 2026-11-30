// Runner for the Milestone 3 Step 0 batched-MCTS phase timing (test/mcts-bench/batched.mcts-bench.ts, vitest.mcts-bench.config.ts)
//
// Usage: npm run bench:mcts                                   (synthetic evaluator, replay mode; 3 runs)
//        npm run bench:mcts -- --evaluator lc0 --provider cpu --threads 16     (live lc0 plus lc0 replay; needs the pinned model)
//        npm run bench:mcts -- --evaluator lc0 --provider dml --device-id 1
//        npm run bench:mcts -- --evaluator lc0 --provider webgpu
//        npm run bench:mcts -- --runs 5 --out <new-file.json>   (copies the combined report; never overwrites)
//        PCZ_BENCH_SMOKE=1 npm run bench:mcts                  (every code path, tiny grid; not a benchmark, --out refused)
// Grid filters pass through the environment: PCZ_MCTS_ROOTS, PCZ_MCTS_BATCHES, PCZ_MCTS_NODES, PCZ_MCTS_PUCT, PCZ_MCTS_WARMUP, PCZ_MCTS_REPS
//
// 1. One 'record' process builds the replay table for the whole grid and writes recording.json; its SHA-256 is pinned for every
//    later process, which refuses a different file (M3). Replay mode in every process therefore serves identical evaluations.
// 2. Each run r starts one process per tier ('1', '2'), in an order rotated by r, never concurrently, so Tier 1 and Tier 2 never
//    share a process (plan §2). Power is read before and after each process, Git provenance at the start and the end, outside timing.
// 3. The runner checks the cross-process correctness fingerprints, Tier 1 overhead (≤ 3 %), loop coverage (≤ 2 %), and Tier 2 validity
//    (M2): Tier 2 gather against Tier 1 gather from the same run, only when both processes did identical work, ≤ 10 %.
//    When Tier 2 is not valid, its phase numbers are reported as invalid; no substitute estimate is produced.
// The model, when used, must match the pinned SHA-256 (scripts/inference-support.mjs verifyModel); nothing is downloaded.
// The plan §6 verdict is not issued: see report.verdict.

import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, release, totalmem } from 'node:os';
import { join } from 'node:path';

import { copyNoOverwrite, gitProvenance, parseOutArg } from './bench-support.mjs';
import { MODEL_PATH, ROOT, sessionOptions, verifyModel } from './inference-support.mjs';

const EXPECTED_BASE = 'b433cb13badb1d44533e2269fab144179fc754b2';
const argv = process.argv.slice(2);
const smoke = process.env.PCZ_BENCH_SMOKE === '1';
const value = (name, fallback) => {
  const i = argv.findIndex((a) => a === name || a.startsWith(`${name}=`));
  if (i < 0) return fallback;
  const v = argv[i].includes('=') ? argv[i].slice(name.length + 1) : argv[i + 1];
  if (v === undefined || v.startsWith('--')) fail(`${name} needs a value`);
  return v;
};
function fail(message) {
  console.error(message);
  process.exit(2);
}

const out = parseOutArg(argv);
if (out.error) fail(out.error);
if (out.path !== null && smoke) fail('--out is refused with PCZ_BENCH_SMOKE=1: smoke numbers are not benchmark results');
if (out.path !== null && existsSync(out.path)) fail(`--out ${out.path} already exists; the runner never overwrites a saved report`);
const runs = Number(value('--runs', smoke ? '1' : '3'));
if (!Number.isSafeInteger(runs) || runs < 1) fail('--runs must be a positive integer');
if (!smoke && runs < 3) console.warn('WARNING: fewer than 3 runs; acceptance criterion 4 needs at least 3 independent processes per configuration');
const evaluator = value('--evaluator', 'synthetic');
if (evaluator !== 'synthetic' && evaluator !== 'lc0') fail('--evaluator must be synthetic or lc0');

let model = null;
let ortConfig = null;
if (evaluator === 'lc0') {
  const provider = value('--provider', 'cpu');
  if (!['cpu', 'dml', 'webgpu'].includes(provider)) fail('--provider must be cpu, dml or webgpu');
  const threads = value('--threads', undefined);
  const deviceId = value('--device-id', undefined);
  ortConfig = { provider: provider === 'dml' ? { name: 'dml', deviceId: Number(deviceId ?? 0) } : { name: provider } };
  if (threads !== undefined) ortConfig.intraOpNumThreads = Number(threads);
  try {
    model = verifyModel();
  } catch (error) {
    fail(`${error.message}. The model is not downloaded by this runner; see scripts/fetch-models.mjs`);
  }
}
const TIERS = ['1', '2'];

const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const outDir = join(ROOT, 'node_modules', '.cache', 'pcz-mcts-bench', stamp);
mkdirSync(outDir, { recursive: true });
const gitAtStart = gitProvenance(ROOT);
const baseIsAncestor = spawnSync('git', ['-C', ROOT, 'merge-base', '--is-ancestor', EXPECTED_BASE, 'HEAD']).status === 0;

function powerState() {
  const reading = { at: new Date().toISOString(), acLine: 'unknown', powerLineStatus: null };
  if (process.platform !== 'win32') return reading;
  const r = spawnSync(
    'powershell.exe',
    ['-NoProfile', '-NonInteractive', '-Command', 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus.ToString()'],
    { encoding: 'utf8', timeout: 30_000 },
  );
  const line = r.status === 0 ? (r.stdout ?? '').trim() : null;
  reading.powerLineStatus = line;
  reading.acLine = line === 'Online' ? 'AC' : line === 'Offline' ? 'battery' : 'unknown';
  return reading;
}

function packageVersion(name) {
  try {
    return JSON.parse(readFileSync(join(ROOT, 'node_modules', name, 'package.json'), 'utf8')).version;
  } catch {
    return null;
  }
}

const baseEnv = { ...process.env, PCZ_BENCH_OUT: outDir, PCZ_MCTS_EVALUATOR: evaluator };
if (evaluator === 'lc0') Object.assign(baseEnv, { PCZ_MCTS_MODEL: MODEL_PATH, PCZ_MCTS_ORT_OPTIONS: JSON.stringify(sessionOptions(ortConfig)) });
const vitest = (env) =>
  spawnSync(process.execPath, [join(ROOT, 'node_modules', 'vitest', 'vitest.mjs'), 'run', '--config', 'vitest.mcts-bench.config.ts'], { cwd: ROOT, stdio: 'inherit', env });

// ---- 1. Shared replay recording (M3) ----

console.log('\n=== record: shared replay table ===');
const recordExit = vitest({ ...baseEnv, PCZ_MCTS_TIER: 'record' }).status;
const recordingFile = join(outDir, 'recording.json');
if (recordExit !== 0 || !existsSync(recordingFile)) {
  console.error(`The record process failed (exit ${recordExit}); nothing was timed`);
  process.exit(1);
}
const recordingSha256 = createHash('sha256').update(readFileSync(recordingFile)).digest('hex');
const recordingSummary = (() => {
  const r = JSON.parse(readFileSync(recordingFile, 'utf8'));
  return { file: 'recording.json', sha256: recordingSha256, entries: r.entries.length, configs: r.configs };
})();

// ---- 2. Timing processes ----

const processes = [];
for (let r = 0; r < runs; r++) {
  const order = TIERS.map((_, i) => TIERS[(i + r) % TIERS.length]);
  for (const tier of order) {
    console.log(`\n=== run ${r + 1}/${runs}, tier ${tier} ===`);
    const before = powerState();
    const t0 = Date.now();
    const child = vitest({ ...baseEnv, PCZ_MCTS_TIER: tier, PCZ_MCTS_RUN: String(r), PCZ_MCTS_RECORDING: recordingFile, PCZ_MCTS_RECORDING_SHA256: recordingSha256 });
    const after = powerState();
    const file = join(outDir, `tier-${tier}-run${r}.json`);
    const data = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : null;
    const power = before.acLine === 'AC' && after.acLine === 'AC' ? 'AC-verified' : before.acLine === 'battery' || after.acLine === 'battery' ? 'battery' : 'unknown';
    if (power !== 'AC-verified') console.warn(`WARNING: run ${r}, tier ${tier} was not measured on verified AC power (${power})`);
    processes.push({ run: r, tier, exitCode: child.status, wallSeconds: (Date.now() - t0) / 1000, power: { label: power, before, after }, data });
  }
}

// ---- 3. Aggregation ----

const median = (xs) => {
  const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (s.length === 0) return NaN;
  const m = (s.length - 1) / 2;
  return (s[Math.floor(m)] + s[Math.ceil(m)]) / 2;
};
const spread = (xs) => {
  const s = xs.filter((x) => Number.isFinite(x));
  return s.length < 2 ? NaN : (Math.max(...s) - Math.min(...s)) / median(s);
};
const proc = (tier, run) => processes.find((p) => p.tier === tier && p.run === run)?.data ?? null;
const timingOf = (tier, run, key, mode) => proc(tier, run)?.timing?.find((t) => t.config === key && t.mode === mode) ?? null;
const correctnessOf = (tier, run, key, mode) => proc(tier, run)?.correctness?.find((c) => c.config === key && c.mode === mode) ?? null;
const sumKey = (s, name) => s?.[name]?.median;

// Acceptance 1 across processes: every process must report the same fingerprints for a (config, mode)
const correctness = [];
const seen = new Map();
for (const p of processes) {
  if (p.data !== null && p.data.recording?.sha256 !== recordingSha256) correctness.push({ id: `run ${p.run} tier ${p.tier}`, mode: 'replay', identicalAcrossProcesses: false, inProcessMismatches: ['loaded a different recording'] });
  for (const c of p.data?.correctness ?? []) {
    const id = `${c.config} [${c.mode}]`;
    const entry = seen.get(id) ?? { id, mode: c.mode, fingerprints: new Set(), inProcessMismatches: [] };
    entry.fingerprints.add(JSON.stringify(c.fingerprints));
    for (const [variant, ok] of Object.entries(c.matchesReference)) if (!ok) entry.inProcessMismatches.push(`run ${p.run} tier ${p.tier}: ${variant}`);
    for (const [k, ok] of Object.entries(c.adapter)) if (!ok) entry.inProcessMismatches.push(`run ${p.run} tier ${p.tier}: adapter.${k}`);
    if (c.mode === 'replay') for (const [k, ok] of Object.entries(c.matchesRecording)) if (!ok) entry.inProcessMismatches.push(`run ${p.run} tier ${p.tier}: recording.${k}`);
    seen.set(id, entry);
  }
}
for (const e of seen.values()) correctness.push({ id: e.id, mode: e.mode, identicalAcrossProcesses: e.fingerprints.size === 1, inProcessMismatches: e.inProcessMismatches });
// With one shared recording, replay results must agree across all processes for lc0 as well as for the synthetic evaluator
const replayCorrectnessFailures = correctness.filter((c) => c.mode === 'replay' && (!c.identicalAcrossProcesses || c.inProcessMismatches.length > 0));
const liveNondeterminism = correctness.filter((c) => c.mode === 'live' && (!c.identicalAcrossProcesses || c.inProcessMismatches.length > 0)).map((c) => c.id);

// Shape of every timed repetition, so two processes can be shown to have timed the same work
const shapes = (t, method) => new Set((t?.reps?.[method] ?? []).map((x) => JSON.stringify([x.batches, x.evaluatedLeaves, x.terminalSimulations, x.collidedBatches])));

const configs = [];
const keys = new Set();
for (const p of processes) for (const t of p.data?.timing ?? []) keys.add(`${t.config}\u0000${t.mode}`);
for (const id of keys) {
  const [key, mode] = id.split('\u0000');
  const perRun = [];
  for (let r = 0; r < runs; r++) {
    const t1 = timingOf('1', r, key, mode);
    const t2 = timingOf('2', r, key, mode);
    const t1s = t1?.summaries?.tier1;
    const t2s = t2?.summaries?.tier2;
    // M2: matched workload = same correctness fingerprints in both processes, and one identical shape for every timed repetition
    const c1 = correctnessOf('1', r, key, mode);
    const c2 = correctnessOf('2', r, key, mode);
    const s1 = shapes(t1, 'tier1');
    const s2 = shapes(t2, 'tier2');
    const matchedWorkload = c1 !== null && c2 !== null && JSON.stringify(c1.fingerprints) === JSON.stringify(c2.fingerprints) && s1.size === 1 && s2.size === 1 && [...s1][0] === [...s2][0];
    const p12 = (sumKey(t2s, 'corrected.P1_select') ?? NaN) + (sumKey(t2s, 'corrected.P2_virtualLoss') ?? NaN);
    const negatives = (t2?.reps?.tier2 ?? []).flatMap((x) => [...(x.negativeCorrectedPhases ?? []), ...(x.tgNegativeCorrectedBatches > 0 ? [`T_g in ${x.tgNegativeCorrectedBatches} batches`] : [])]);
    perRun.push({
      run: r,
      matchedWorkload,
      t1RunBatchPerBatchMs: median((t1?.reps?.tier1 ?? []).map((x) => x.perBatchMedianMs?.runBatch)),
      t1SumRunBatchMs: sumKey(t1s, 'sumRunBatchMs'),
      t1GatherMs: sumKey(t1s, 'gatherMs'),
      t1EvaluateMs: sumKey(t1s, 'evaluateMs'),
      t1PostMs: sumKey(t1s, 'postMs'),
      t2GatherMs: sumKey(t2s, 'gatherMs'),
      tier1Overhead: t1?.derived?.tier1Overhead,
      worstLoopCoverageError: t1?.derived?.worstLoopCoverageError,
      adapterOverheadMs: t1?.derived?.adapterOverheadMs,
      // M2: the acceptance quantity, Tier 2 gather over Tier 1 gather on the same work
      tier2GatherOverheadVsTier1: matchedWorkload ? sumKey(t2s, 'gatherMs') / sumKey(t1s, 'gatherMs') - 1 : NaN,
      tier2GatherOverheadVsPassthrough: t2?.derived?.tier2GatherOverheadVsPassthrough,
      F_core: sumKey(t2s, 'F_core'),
      F_extended: sumKey(t2s, 'F_extended'),
      // Corrected P1 + P2 over Tier 1's unperturbed Σ runBatch from the same run
      F_core_overTier1: matchedWorkload ? p12 / sumKey(t1s, 'sumRunBatchMs') : NaN,
      T_g_perBatchMs: sumKey(t2s, 'perBatchMedianTgMs'),
      T_g_raw_perBatchMs: sumKey(t2s, 'perBatchMedianTgRawMs'),
      chessLayerOverSelection: sumKey(t2s, 'chessLayerOverSelection'),
      negativeCorrections: [...new Set(negatives)],
    });
  }
  const col = (name) => perRun.map((x) => x[name]);
  const agg = (name) => ({ median: median(col(name)), spread: spread(col(name)) });
  const t1Ok = col('tier1Overhead').every((x) => Number.isFinite(x) && x <= 0.03);
  const coverageOk = col('worstLoopCoverageError').every((x) => Number.isFinite(x) && x <= 0.02);
  const matched = col('matchedWorkload').every(Boolean);
  const t2Ok = matched && col('tier2GatherOverheadVsTier1').every((x) => Number.isFinite(x) && x <= 0.1);
  const correctionsOk = perRun.every((x) => x.negativeCorrections.length === 0);
  const numeric = Object.keys(perRun[0] ?? {}).filter((n) => !['run', 'matchedWorkload', 'negativeCorrections'].includes(n));
  configs.push({
    config: key,
    mode,
    perRun,
    medians: Object.fromEntries(numeric.map((n) => [n, agg(n)])),
    checks: {
      tier1OverheadWithin3pct: t1Ok,
      loopCoverageWithin2pct: coverageOk,
      matchedWorkload: matched,
      tier2Valid: t2Ok,
      correctionsNonNegative: correctionsOk,
      // Tier 2 phase numbers (F, T_g, chess/selection) are usable only when this is 'valid'
      tier2Phases: !matched ? 'INVALID: Tier 1 and Tier 2 processes did not time identical work' : !t2Ok ? 'INVALID: Tier 2 gather overhead over Tier 1 exceeds 10 %' : !correctionsOk ? 'INVALID: negative overhead-corrected values' : 'valid',
      runMedianSpreadOver10pct: ['t1SumRunBatchMs', 'F_core', 'T_g_perBatchMs'].filter((n) => agg(n).spread > 0.1),
    },
  });
}

const gitAtEnd = gitProvenance(ROOT);
const report = {
  schema: 'pcz-mcts-bench-report/2',
  stamp,
  smoke,
  plan: 'Milestone 3 Step 0 measurement plan (read-only plan of 2026-11-19), §1–§6 and acceptance criteria 1–7, with audit corrections B1, M1, M2, M3',
  provenance: {
    expectedBase: EXPECTED_BASE,
    baseIsAncestorOfHead: baseIsAncestor,
    git: { atStart: gitAtStart, atEnd: gitAtEnd, unchangedDuringRun: gitAtStart.available && gitAtEnd.available && gitAtStart.head === gitAtEnd.head && gitAtStart.fingerprint === gitAtEnd.fingerprint },
    node: process.version,
    versions: { vitest: packageVersion('vitest'), onnxruntimeNode: packageVersion('onnxruntime-node'), chessJs: packageVersion('chess.js'), typescript: packageVersion('typescript') },
    host: { cpu: cpus()[0]?.model.trim(), logicalCpus: cpus().length, totalMemGiB: +(totalmem() / 2 ** 30).toFixed(1), os: `${process.platform} ${release()}` },
    power: processes.every((p) => p.power.label === 'AC-verified') ? 'AC-verified' : processes.some((p) => p.power.label === 'battery') ? 'battery' : 'unknown',
    evaluator,
    ortConfig,
    model,
    recording: recordingSummary,
    filters: Object.fromEntries(Object.entries(process.env).filter(([k]) => k.startsWith('PCZ_MCTS_') || k === 'PCZ_BENCH_SMOKE')),
  },
  correctness: { replayFailures: replayCorrectnessFailures, liveNondeterministic: liveNondeterminism, all: correctness },
  configs,
  verdict: {
    issued: false,
    reason:
      'Step 0 characterizes the shipped implementation only; the lean CPU baseline of plan §4(b) is deferred, and live runs on a GPU ORT provider are needed. ' +
      'Replay-mode F is an upper bound only and must not be used to decide',
  },
  // Raw per-process reports (every repetition, per-batch T_g raw values and probe counts, calibration), so every summary is auditable
  processes,
};
const reportFile = join(outDir, 'mcts-bench-report.json');
writeFileSync(reportFile, JSON.stringify(report));
const copy = out.path === null ? null : copyNoOverwrite(reportFile, out.path);
if (copy !== null && !copy.copied) console.error(`--out: ${copy.error}. The report is still at ${reportFile}`);

const f = (x, d = 3) => (x === undefined || !Number.isFinite(x) ? '-' : Math.abs(x) < 0.01 && x !== 0 ? x.toExponential(2) : x.toFixed(d));
const pct = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(1)}%` : '-');
console.log(`\n=== Batched MCTS phase timing, medians over ${runs} run(s)${smoke ? ' — SMOKE RUN, not benchmark results' : ''} ===`);
console.log('config [mode]'.padEnd(46), 'runBatch/b  F_core/T1  T_g/b ms  T_g raw  chess/sel  T1 ovh  T2 ovh  tier2 phases');
for (const c of configs) {
  const m = c.medians;
  const flags = [!c.checks.tier1OverheadWithin3pct && 'T1>3%', !c.checks.loopCoverageWithin2pct && 'cov>2%', ...c.checks.runMedianSpreadOver10pct.map((n) => `spread:${n}`)].filter(Boolean);
  console.log(
    `${c.config} [${c.mode}]`.padEnd(46),
    f(m.t1RunBatchPerBatchMs?.median).padStart(10),
    pct(m.F_core_overTier1?.median).padStart(10),
    f(m.T_g_perBatchMs?.median).padStart(9),
    f(m.T_g_raw_perBatchMs?.median).padStart(8),
    f(m.chessLayerOverSelection?.median, 2).padStart(10),
    pct(m.tier1Overhead?.median).padStart(7),
    pct(m.tier2GatherOverheadVsTier1?.median).padStart(7),
    ` ${c.checks.tier2Phases}`,
    flags.join(' '),
  );
}
console.log(`\nRecording: ${recordingSummary.entries} evaluations, sha256 ${recordingSha256}`);
console.log(`Replay correctness failures: ${replayCorrectnessFailures.length}${liveNondeterminism.length ? `; live mode differed between runs for ${liveNondeterminism.length} configurations` : ''}`);
console.log(`Power: ${report.provenance.power}`);
console.log(`Git: ${gitAtStart.available ? `${gitAtStart.head} (${gitAtStart.dirty ? `dirty, ${gitAtStart.changedFiles} changed files` : 'clean'})` : gitAtStart.error}; base ${EXPECTED_BASE.slice(0, 7)} is ${baseIsAncestor ? '' : 'NOT '}an ancestor of HEAD`);
console.log('Verdict: not issued (see report.verdict)');
console.log(`Report: ${reportFile}${copy?.copied ? `\nCopied to: ${out.path}` : ''}`);
const ok = processes.every((p) => p.exitCode === 0 && p.data !== null) && replayCorrectnessFailures.length === 0 && (copy === null || copy.copied);
process.exit(ok ? 0 : 1);
