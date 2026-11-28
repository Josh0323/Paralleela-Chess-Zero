// Runner for the Phase A live-inference evaluation (test/phase-a-eval/live.eval.ts, vitest.phase-a-eval.config.ts)
//
// Usage: node scripts/eval-phase-a.mjs                       (validate, then 3 timing runs; DirectML device 1; RTX 5060 for WebGPU)
//        node scripts/eval-phase-a.mjs --runs 3 --reps 5 --warmup 1 --out docs/benchmarks/NEW_FILE.json
//        node scripts/eval-phase-a.mjs --smoke                (tiny budget, every code path; not a benchmark, --out refused)
//        node scripts/eval-phase-a.mjs --skip-validate        (timing only)
// Options: --device-id <dml id> (default 1), --adapter <dawn adapter name> (default NVIDIA GeForce RTX 5060 Laptop GPU),
//          --nodes <n> (default 800), --batches 16,64, --roots start,seeded-midgame
//
// 1. One 'validate' process: live GpuBatchedMcts correctness, deterministic replay equivalence with BatchedMcts, and a live comparison
// 2. One 'time' process per run, never concurrent: SerialMcts, BatchedMcts and GpuBatchedMcts in rotated order; power and Git
//    provenance are read outside timing
// 3. Aggregation: per (root, method, B) the median over all repetitions and the spread of the per-run medians; a CSV for figures
// The model must match the pinned SHA-256 (scripts/inference-support.mjs verifyModel); nothing is downloaded. No speedup verdict is issued.

import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, release, totalmem } from 'node:os';
import { join } from 'node:path';

import { copyNoOverwrite, gitProvenance, parseOutArg } from './bench-support.mjs';
import { MODEL_PATH, ROOT, sessionOptions, verifyModel } from './inference-support.mjs';

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(name);
const value = (name, fallback) => {
  const i = argv.findIndex((a) => a === name || a.startsWith(`${name}=`));
  if (i < 0) return fallback;
  return argv[i].includes('=') ? argv[i].slice(name.length + 1) : argv[i + 1];
};
const fail = (message) => {
  console.error(message);
  process.exit(2);
};

const smoke = flag('--smoke');
const out = parseOutArg(argv);
if (out.error) fail(out.error);
if (out.path !== null && smoke) fail('--out is refused with --smoke: smoke numbers are not benchmark results');
if (out.path !== null && existsSync(out.path)) fail(`--out ${out.path} already exists; the runner never overwrites a saved report`);
const runs = Number(value('--runs', smoke ? '1' : '3'));
const reps = Number(value('--reps', smoke ? '1' : '5'));
const warmup = Number(value('--warmup', smoke ? '0' : '1'));
const nodes = Number(value('--nodes', smoke ? '64' : '800'));
const batches = value('--batches', '16,64');
const roots = value('--roots', 'start,seeded-midgame');
const deviceId = Number(value('--device-id', '1'));
const adapter = value('--adapter', 'NVIDIA GeForce RTX 5060 Laptop GPU');
if (![runs, reps, nodes].every((x) => Number.isSafeInteger(x) && x >= 1) || !Number.isSafeInteger(warmup) || warmup < 0) fail('--runs, --reps, --nodes must be positive integers and --warmup ≥ 0');

let model;
try {
  model = verifyModel();
} catch (error) {
  fail(`${error.message}. The model is not downloaded by this runner`);
}
const ortConfig = { provider: { name: 'dml', deviceId } };
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const outDir = join(ROOT, 'node_modules', '.cache', 'pcz-phase-a-eval', stamp);
mkdirSync(outDir, { recursive: true });
const gitAtStart = gitProvenance(ROOT);

function powerState() {
  if (process.platform !== 'win32') return 'unknown';
  const r = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus.ToString()'], { encoding: 'utf8', timeout: 30_000 });
  const line = r.status === 0 ? (r.stdout ?? '').trim() : '';
  return line === 'Online' ? 'AC' : line === 'Offline' ? 'battery' : 'unknown';
}

const baseEnv = {
  ...process.env,
  PCZ_EVAL_OUT: outDir,
  PCZ_EVAL_NODES: String(nodes),
  PCZ_EVAL_BATCHES: batches,
  PCZ_EVAL_ROOTS: roots,
  PCZ_EVAL_REPS: String(reps),
  PCZ_EVAL_WARMUP: String(warmup),
  PCZ_MCTS_MODEL: MODEL_PATH,
  PCZ_MCTS_ORT_OPTIONS: JSON.stringify(sessionOptions(ortConfig)),
  PCZ_GPU_ADAPTER: adapter,
  PCZ_GPU_BACKEND: 'd3d12',
};
const vitest = (env) => spawnSync(process.execPath, [join(ROOT, 'node_modules', 'vitest', 'vitest.mjs'), 'run', '--config', 'vitest.phase-a-eval.config.ts'], { cwd: ROOT, stdio: 'inherit', env });

const processes = [];
if (!flag('--skip-validate')) {
  console.log('\n=== validate ===');
  const before = powerState();
  const t0 = Date.now();
  const r = vitest({ ...baseEnv, PCZ_EVAL_MODE: 'validate', PCZ_EVAL_RUN: '0' });
  processes.push({ mode: 'validate', exitCode: r.status, wallSeconds: (Date.now() - t0) / 1000, power: [before, powerState()] });
  if (r.status !== 0) console.error('VALIDATION FAILED: timing results below are not interpretable as correct searches');
}
for (let run = 0; run < runs; run++) {
  console.log(`\n=== time run ${run + 1}/${runs} ===`);
  const before = powerState();
  const t0 = Date.now();
  const r = vitest({ ...baseEnv, PCZ_EVAL_MODE: 'time', PCZ_EVAL_RUN: String(run) });
  processes.push({ mode: 'time', run, exitCode: r.status, wallSeconds: (Date.now() - t0) / 1000, power: [before, powerState()] });
}

// ---- Aggregation ----

const median = (xs) => {
  const s = xs.filter(Number.isFinite).sort((a, b) => a - b);
  if (s.length === 0) return null;
  const m = (s.length - 1) / 2;
  return (s[Math.floor(m)] + s[Math.ceil(m)]) / 2;
};
const records = [];
for (let run = 0; run < runs; run++) {
  const file = join(outDir, `time-run${run}.json`);
  if (existsSync(file)) records.push(...JSON.parse(readFileSync(file, 'utf8')).records);
}
const groups = new Map();
for (const r of records) {
  const key = `${r.root}|${r.method}|B${r.batchSize}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(r);
}
const metrics = {
  totalMs: (r) => r.totalMs,
  // create = root evaluation, plus (GpuBatchedMcts) shader pipeline compilation and arena upload, once per search
  createMs: (r) => r.createMs,
  loopMs: (r) => r.loopMs,
  simulationsPerSecond: (r) => (1000 * r.simulations) / r.totalMs,
  loopSimulationsPerSecond: (r) => (1000 * r.simulations) / r.loopMs,
  evaluatorMs: (r) => r.evaluatorMs,
  nonEvaluatorMs: (r) => r.totalMs - r.evaluatorMs,
  evaluatorCalls: (r) => r.evaluatorCalls,
  gpuRoundMs: (r) => r.gpuRoundMs,
  gpuRounds: (r) => r.gpuRounds,
  ambiguityResolutions: (r) => r.protocol?.ambiguityResolutions ?? null,
};
const summary = [...groups.entries()].map(([key, rs]) => {
  const [root, method, b] = key.split('|');
  const row = { root, method, batchSize: Number(b.slice(1)), samples: rs.length };
  for (const [name, f] of Object.entries(metrics)) {
    const all = rs.map(f).filter((x) => x !== null);
    if (all.length === 0) continue;
    const perRun = [...new Set(rs.map((r) => r.run))].map((run) => median(rs.filter((r) => r.run === run).map(f)));
    const m = median(perRun);
    row[name] = { median: median(all), min: Math.min(...all), max: Math.max(...all), runMedianSpread: perRun.length > 1 && m ? (Math.max(...perRun) - Math.min(...perRun)) / m : null };
  }
  const greedy = {};
  for (const r of rs) greedy[r.greedyAction] = (greedy[r.greedyAction] ?? 0) + 1;
  row.greedyActions = greedy;
  return row;
});

const report = {
  schema: 'pcz-phase-a-eval/1',
  stamp,
  smoke,
  provenance: {
    git: { atStart: gitAtStart, atEnd: gitProvenance(ROOT) },
    node: process.version,
    host: { cpu: cpus()[0]?.model.trim(), logicalCpus: cpus().length, totalMemGiB: +(totalmem() / 2 ** 30).toFixed(1), os: `${process.platform} ${release()}` },
    model,
    ortConfig,
    webgpuAdapter: adapter,
    workload: { roots, nodes, batches, runs, reps, warmup, puct: 'pmcts-v4 (PMCTS v4 Table 1, unvisited value 0)' },
    power: processes.every((p) => p.power.every((x) => x === 'AC')) ? 'AC-verified' : processes.some((p) => p.power.includes('battery')) ? 'battery' : 'unknown',
  },
  processes,
  validation: existsSync(join(outDir, 'validate.json')) ? JSON.parse(readFileSync(join(outDir, 'validate.json'), 'utf8')) : null,
  summary,
  verdict: { issued: false, reason: 'Measurements only. Batching effect: SerialMcts vs BatchedMcts. GPU-descent effect: BatchedMcts vs GpuBatchedMcts at the same B on the same session' },
  records,
};
const reportFile = join(outDir, 'phase-a-eval-report.json');
writeFileSync(reportFile, JSON.stringify(report));
const csv = ['root,method,batchSize,samples,totalMs_median,totalMs_min,totalMs_max,createMs_median,loopMs_median,loopMs_min,loopMs_max,simsPerSec_median,loopSimsPerSec_median,evaluatorMs_median,nonEvaluatorMs_median,evaluatorCalls_median,gpuRoundMs_median,gpuRounds_median,ambiguityResolutions_median,runMedianSpread_totalMs,runMedianSpread_loopMs'];
for (const r of summary) {
  const g = (k, f = 'median') => (r[k]?.[f] ?? '');
  csv.push([r.root, r.method, r.batchSize, r.samples, g('totalMs'), g('totalMs', 'min'), g('totalMs', 'max'), g('createMs'), g('loopMs'), g('loopMs', 'min'), g('loopMs', 'max'), g('simulationsPerSecond'), g('loopSimulationsPerSecond'), g('evaluatorMs'), g('nonEvaluatorMs'), g('evaluatorCalls'), g('gpuRoundMs'), g('gpuRounds'), g('ambiguityResolutions'), g('totalMs', 'runMedianSpread'), g('loopMs', 'runMedianSpread')].join(','));
}
writeFileSync(join(outDir, 'phase-a-eval-summary.csv'), csv.join('\n') + '\n');
let copied = null;
if (out.path !== null) {
  copied = copyNoOverwrite(reportFile, out.path);
  if (copied.copied) writeFileSync(out.path.replace(/\.json$/, '') + '.csv', csv.join('\n') + '\n');
}

const f1 = (x) => (x === null || x === undefined ? '-' : x.toFixed(1));
console.log(`\n=== Phase A live evaluation, ${nodes} simulations, medians over ${runs} run(s) × ${reps} rep(s)${smoke ? ' — SMOKE, not benchmark results' : ''} ===`);
console.log('root'.padEnd(16), 'method'.padEnd(8), 'B'.padStart(3), 'total ms'.padStart(10), 'create'.padStart(8), 'loop ms'.padStart(9), 'loop s/s'.padStart(9), 'eval ms'.padStart(9), 'other ms'.padStart(9), 'calls'.padStart(6), 'gpu ms'.padStart(8), 'rounds'.padStart(7), 'resol.'.padStart(7), 'spread'.padStart(7));
for (const r of summary.sort((a, b) => a.root.localeCompare(b.root) || a.batchSize - b.batchSize || a.method.localeCompare(b.method))) {
  console.log(
    r.root.padEnd(16),
    r.method.padEnd(8),
    String(r.batchSize).padStart(3),
    f1(r.totalMs?.median).padStart(10),
    f1(r.createMs?.median).padStart(8),
    f1(r.loopMs?.median).padStart(9),
    f1(r.loopSimulationsPerSecond?.median).padStart(9),
    f1(r.evaluatorMs?.median).padStart(9),
    f1(r.nonEvaluatorMs?.median).padStart(9),
    f1(r.evaluatorCalls?.median).padStart(6),
    f1(r.gpuRoundMs?.median).padStart(8),
    f1(r.gpuRounds?.median).padStart(7),
    f1(r.ambiguityResolutions?.median).padStart(7),
    (r.totalMs?.runMedianSpread === null || r.totalMs?.runMedianSpread === undefined ? '-' : `${(100 * r.totalMs.runMedianSpread).toFixed(1)}%`).padStart(7),
  );
}
const v = report.validation;
console.log(`\nValidation: ${v === null ? 'not run' : v.failures.length === 0 ? 'PASSED' : `FAILED (${v.failures.length})`}; power ${report.provenance.power}`);
console.log(`Report: ${reportFile}${copied?.copied ? `\nCopied to: ${out.path}` : ''}`);
const ok = processes.every((p) => p.exitCode === 0) && (copied === null || copied.copied);
process.exit(ok ? 0 : 1);
