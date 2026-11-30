// Runner for the Phase B live-inference evaluation (test/phase-b-eval/live.eval.ts, vitest.phase-b-eval.config.ts)
// Conventions follow scripts/eval-phase-a.mjs, which is not changed: pinned model, separate processes, AC power and Git provenance
//
// Usage: node scripts/eval-phase-b.mjs                       (DML probe, validate, then 3 timing runs; DirectML device 1; RTX 5060 for WebGPU)
//        node scripts/eval-phase-b.mjs --runs 3 --reps 5 --warmup 1 --out docs/benchmarks/NEW_FILE.json
//        node scripts/eval-phase-b.mjs --smoke                (1 run, 1 rep, no warm-up; not a benchmark, --out refused)
//        node scripts/eval-phase-b.mjs --skip-validate --skip-probe   (timing only)
// Options: --device-id <dml id> (default 1), --adapter <dawn adapter name> (default NVIDIA GeForce RTX 5060 Laptop GPU),
//          --particles 16,64,256, --trajectories 4096 (nominal particle trajectories per search; iterations = trajectories / N),
//          --roots start,seeded-midgame, --seed 565, --shape padded|exact (network batch shape, see the harness header)
//
// 1. One 'dml-probe' process: per N, a session warmed at N timed at N and smaller sizes (justifies --shape padded)
// 2. One 'validate' process: live CPU/GPU-selected correctness and exact replay equivalence
// 3. One 'time' process per run, never concurrent; power and Git provenance are read outside timing
// 4. Aggregation: per (root, N, selector) the median over all repetitions and the spread of per-run medians; paired GPU/CPU ratios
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
const trajectories = Number(value('--trajectories', '4096'));
const particles = value('--particles', '16,64,256');
const roots = value('--roots', 'start,seeded-midgame');
const seed = Number(value('--seed', '565'));
const shape = value('--shape', 'padded');
const deviceId = Number(value('--device-id', '1'));
const adapter = value('--adapter', 'NVIDIA GeForce RTX 5060 Laptop GPU');
if (![runs, reps, trajectories].every((x) => Number.isSafeInteger(x) && x >= 1) || !Number.isSafeInteger(warmup) || warmup < 0) fail('--runs, --reps, --trajectories must be positive integers and --warmup ≥ 0');
if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) fail('--seed must be a u32');
if (shape !== 'padded' && shape !== 'exact') fail('--shape must be padded or exact');
const Ns = particles.split(',').map(Number);
if (!Ns.every((n) => Number.isSafeInteger(n) && n >= 1 && trajectories % n === 0)) fail(`every N in --particles must divide --trajectories ${trajectories}`);

let model;
try {
  model = verifyModel();
} catch (error) {
  fail(`${error.message}. The model is not downloaded by this runner`);
}
const ortConfig = { provider: { name: 'dml', deviceId } };
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const outDir = join(ROOT, 'node_modules', '.cache', 'pcz-phase-b-eval', stamp);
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
  PCZ_EVAL_TRAJECTORIES: String(trajectories),
  PCZ_EVAL_PARTICLES: particles,
  PCZ_EVAL_ROOTS: roots,
  PCZ_EVAL_SEED: String(seed),
  PCZ_EVAL_SHAPE: shape,
  PCZ_EVAL_REPS: String(reps),
  PCZ_EVAL_WARMUP: String(warmup),
  PCZ_MCTS_MODEL: MODEL_PATH,
  PCZ_MCTS_ORT_OPTIONS: JSON.stringify(sessionOptions(ortConfig)),
  PCZ_GPU_ADAPTER: adapter,
  PCZ_GPU_BACKEND: 'd3d12',
};
const vitest = (env) => spawnSync(process.execPath, [join(ROOT, 'node_modules', 'vitest', 'vitest.mjs'), 'run', '--config', 'vitest.phase-b-eval.config.ts'], { cwd: ROOT, stdio: 'inherit', env });

const processes = [];
function step(mode, run, label) {
  console.log(`\n=== ${label} ===`);
  const before = powerState();
  const t0 = Date.now();
  const r = vitest({ ...baseEnv, PCZ_EVAL_MODE: mode, PCZ_EVAL_RUN: String(run) });
  processes.push({ mode, run, exitCode: r.status, wallSeconds: (Date.now() - t0) / 1000, power: [before, powerState()] });
  return r.status;
}
if (!flag('--skip-probe')) step('dml-probe', 0, 'DirectML batch-shape probe');
if (!flag('--skip-validate')) {
  if (step('validate', 0, 'validate') !== 0) console.error('VALIDATION FAILED: timing results below are not interpretable as correct searches');
}
for (let run = 0; run < runs; run++) step('time', run, `time run ${run + 1}/${runs}`);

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
const sum = (xs) => xs.reduce((s, x) => s + x, 0);
const metrics = {
  totalMs: (r) => r.totalMs,
  // setup = GPU selector creation (pipeline compilation, buffer allocation; GPU only) + ParticleMcts.create (root evaluation, first snapshot)
  setupMs: (r) => r.setupMs,
  selectorSetupMs: (r) => r.selectorSetupMs,
  searchCreateMs: (r) => r.searchCreateMs,
  loopMs: (r) => r.loopMs,
  // host-observed select() latency: CPU traversal, or GPU upload + dispatch + readback (not kernel time)
  selectorMs: (r) => r.selectorMs,
  selectorMsPerIteration: (r) => r.selectorMs / r.iterations,
  evaluatorMs: (r) => r.evaluatorMs,
  networkMs: (r) => r.networkMs,
  // loop time outside selection and evaluation: expansion (play, status), reweighting, backup, policy and threshold refresh
  otherLoopMs: (r) => r.loopMs - r.selectorMs - (r.evaluatorMs - r.evaluatorPerCallMs[0]),
  trajectoriesPerSecond: (r) => (1000 * r.trajectories) / r.totalMs,
  loopTrajectoriesPerSecond: (r) => (1000 * r.trajectories) / r.loopMs,
  uniqueEvaluatedPerSecond: (r) => (1000 * r.uniqueEvaluated) / r.totalMs,
  loopUniqueEvaluatedPerSecond: (r) => (1000 * r.uniqueEvaluated) / r.loopMs,
  evaluatorCalls: (r) => r.evaluatorCalls,
  meanBatch: (r) => sum(r.evaluatorBatchSizes.slice(1)) / Math.max(1, r.evaluatorBatchSizes.length - 1),
  uniqueEvaluated: (r) => r.uniqueEvaluated,
  duplicateTrajectories: (r) => r.duplicateTrajectories,
  terminalTrajectories: (r) => r.terminalTrajectories,
  createdNodes: (r) => r.createdNodes,
  createdTerminalNodes: (r) => r.createdTerminalNodes,
};
const groups = new Map();
for (const r of records) {
  const key = `${r.root}|${r.particles}|${r.selector}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(r);
}
const stat = (rs, f) => {
  const all = rs.map(f).filter(Number.isFinite);
  if (all.length === 0) return null;
  const perRun = [...new Set(rs.map((r) => r.run))].map((run) => median(rs.filter((r) => r.run === run).map(f)));
  const m = median(perRun);
  return { median: median(all), min: Math.min(...all), max: Math.max(...all), runMedianSpread: perRun.length > 1 && m ? (Math.max(...perRun) - Math.min(...perRun)) / m : null };
};
const summary = [...groups.entries()].map(([key, rs]) => {
  const [root, n, selector] = key.split('|');
  const row = { root, particles: Number(n), iterations: rs[0].iterations, selector, samples: rs.length };
  for (const [name, f] of Object.entries(metrics)) row[name] = stat(rs, f);
  const moves = {};
  for (const r of rs) moves[r.move] = (moves[r.move] ?? 0) + 1;
  row.moves = moves;
  return row;
});
// Paired GPU/CPU ratios: the same root, N, run and repetition (one process, one inference session)
const paired = [];
for (const g of records.filter((r) => r.selector === 'gpu')) {
  const c = records.find((r) => r.selector === 'cpu' && r.root === g.root && r.particles === g.particles && r.run === g.run && r.rep === g.rep);
  if (c === undefined) continue;
  paired.push({
    root: g.root,
    particles: g.particles,
    run: g.run,
    rep: g.rep,
    totalRatio: g.totalMs / c.totalMs,
    loopRatio: g.loopMs / c.loopMs,
    selectorRatio: g.selectorMs / c.selectorMs,
    selectorDeltaMs: g.selectorMs - c.selectorMs,
    setupDeltaMs: g.setupMs - c.setupMs,
    evaluatorDeltaMs: g.evaluatorMs - c.evaluatorMs,
    sameMove: g.move === c.move,
    sameUniqueEvaluated: g.uniqueEvaluated === c.uniqueEvaluated,
  });
}
const pairedSummary = [];
for (const key of new Set(paired.map((p) => `${p.root}|${p.particles}`))) {
  const ps = paired.filter((p) => `${p.root}|${p.particles}` === key);
  const [root, n] = key.split('|');
  const row = { root, particles: Number(n), pairs: ps.length, sameMove: ps.filter((p) => p.sameMove).length, sameUniqueEvaluated: ps.filter((p) => p.sameUniqueEvaluated).length };
  for (const name of ['totalRatio', 'loopRatio', 'selectorRatio', 'selectorDeltaMs', 'setupDeltaMs', 'evaluatorDeltaMs']) {
    const xs = ps.map((p) => p[name]);
    row[name] = { median: median(xs), min: Math.min(...xs), max: Math.max(...xs) };
  }
  pairedSummary.push(row);
}

const readJson = (name) => (existsSync(join(outDir, name)) ? JSON.parse(readFileSync(join(outDir, name), 'utf8')) : null);
const report = {
  schema: 'pcz-phase-b-eval/1',
  stamp,
  smoke,
  provenance: {
    git: { atStart: gitAtStart, atEnd: gitProvenance(ROOT) },
    node: process.version,
    host: { cpu: cpus()[0]?.model.trim(), logicalCpus: cpus().length, totalMemGiB: +(totalmem() / 2 ** 30).toFixed(1), os: `${process.platform} ${release()}` },
    model,
    ortConfig,
    webgpuAdapter: adapter,
    workload: { roots, particles: Ns, trajectories, iterations: Ns.map((n) => trajectories / n), seed, shape, runs, reps, warmup, pmcts: 'PMCTS v4 Alg. 2 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md), η = 1.5, c_visit = 50, c_scale = 0.1, D = 128' },
    timing: {
      gpuKernelTime: 'not measured: the production selector issues no timestamp queries; selectorMs is host-observed select() latency (dirty upload, dispatch, readback, output decode)',
      excluded: 'inference-session and WebGPU-device creation, once per process',
    },
    power: processes.every((p) => p.power.every((x) => x === 'AC')) ? 'AC-verified' : processes.some((p) => p.power.includes('battery')) ? 'battery' : 'unknown',
  },
  processes,
  dmlProbe: readJson('dml-probe.json'),
  validation: readJson('validate.json'),
  summary,
  paired: pairedSummary,
  verdict: { issued: false, reason: 'Measurements only. GPU-selection effect: GPU-selected vs CPU-selected ParticleMcts at the same root, N, seed and session. Equal particle budgets are not equal inference workloads: compare uniqueEvaluated' },
  records,
  pairs: paired,
};
const reportFile = join(outDir, 'phase-b-eval-report.json');
writeFileSync(reportFile, JSON.stringify(report));
const cols = ['totalMs', 'setupMs', 'selectorSetupMs', 'loopMs', 'selectorMs', 'selectorMsPerIteration', 'evaluatorMs', 'networkMs', 'otherLoopMs', 'trajectoriesPerSecond', 'loopTrajectoriesPerSecond', 'uniqueEvaluatedPerSecond', 'evaluatorCalls', 'meanBatch', 'uniqueEvaluated', 'duplicateTrajectories', 'terminalTrajectories', 'createdNodes'];
const csv = [['root', 'particles', 'iterations', 'selector', 'samples', ...cols.map((c) => `${c}_median`), 'totalMs_min', 'totalMs_max', 'runMedianSpread_totalMs'].join(',')];
for (const r of summary) csv.push([r.root, r.particles, r.iterations, r.selector, r.samples, ...cols.map((c) => r[c]?.median ?? ''), r.totalMs?.min ?? '', r.totalMs?.max ?? '', r.totalMs?.runMedianSpread ?? ''].join(','));
writeFileSync(join(outDir, 'phase-b-eval-summary.csv'), csv.join('\n') + '\n');
let copied = null;
if (out.path !== null) {
  copied = copyNoOverwrite(reportFile, out.path);
  if (copied.copied) writeFileSync(out.path.replace(/\.json$/, '') + '.csv', csv.join('\n') + '\n');
}

const f1 = (x) => (x === null || x === undefined ? '-' : x.toFixed(1));
const v = report.validation;
if (report.dmlProbe !== null) {
  console.log('\n=== DirectML probe: median ms per network call (session warmed at N) ===');
  for (const row of report.dmlProbe.rows) console.log(`warmed N=${String(row.warmedAt).padStart(3)}  size ${String(row.size).padStart(3)}: ${f1(median(row.ms))} ms`);
}
if (v !== null) {
  console.log('\n=== Validation ===');
  for (const r of v.results) {
    const c = r.live.cpu;
    console.log(`${r.config.padEnd(28)} replay cpu=${r.replay.cpuEqual} gpu=${r.replay.gpuEqual} states=${r.replay.recordedStates}  live move cpu/gpu ${c.move}/${r.live.gpu.move} identical=${r.live.identicalSearch}  unique=${c.uniqueEvaluated} dup=${c.duplicateTrajectories} term=${c.terminalTrajectories} nodes=${c.nodeCount}  problems=${r.problems.length}`);
  }
}
console.log(`\n=== Phase B timing, ${trajectories} nominal trajectories, medians over ${runs} run(s) × ${reps} rep(s)${smoke ? ' — SMOKE, not benchmark results' : ''} ===`);
console.log('root'.padEnd(15), 'N'.padStart(4), 'M'.padStart(4), 'sel'.padEnd(4), 'total'.padStart(8), 'setup'.padStart(7), 'loop'.padStart(8), 'select'.padStart(8), 'eval'.padStart(8), 'net'.padStart(8), 'other'.padStart(7), 'traj/s'.padStart(8), 'uniq/s'.padStart(7), 'calls'.padStart(6), 'batch'.padStart(6), 'uniq'.padStart(5), 'dup'.padStart(5), 'term'.padStart(5));
for (const r of summary.sort((a, b) => a.root.localeCompare(b.root) || a.particles - b.particles || a.selector.localeCompare(b.selector))) {
  const m = (k) => f1(r[k]?.median);
  console.log(r.root.padEnd(15), String(r.particles).padStart(4), String(r.iterations).padStart(4), r.selector.padEnd(4), m('totalMs').padStart(8), m('setupMs').padStart(7), m('loopMs').padStart(8), m('selectorMs').padStart(8), m('evaluatorMs').padStart(8), m('networkMs').padStart(8), m('otherLoopMs').padStart(7), m('trajectoriesPerSecond').padStart(8), m('uniqueEvaluatedPerSecond').padStart(7), m('evaluatorCalls').padStart(6), m('meanBatch').padStart(6), m('uniqueEvaluated').padStart(5), m('duplicateTrajectories').padStart(5), m('terminalTrajectories').padStart(5));
}
console.log(`\nValidation: ${v === null ? 'not run' : v.failures.length === 0 ? 'PASSED' : `FAILED (${v.failures.length})`}; power ${report.provenance.power}`);
const wall = processes.map((p) => `${p.mode}${p.mode === 'time' ? p.run : ''} ${p.wallSeconds.toFixed(0)} s`).join(', ');
console.log(`Process wall times: ${wall}`);
console.log(`Report: ${reportFile}${copied?.copied ? `\nCopied to: ${out.path}` : ''}`);
const ok = processes.every((p) => p.exitCode === 0) && (copied === null || copied.copied);
process.exit(ok ? 0 : 1);
