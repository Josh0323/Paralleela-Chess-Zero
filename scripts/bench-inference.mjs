// Milestone 2 full-network ONNX Runtime inference benchmark (Node only): the same lc0 model on Node CPU, DirectML and WebGPU
// These are onnxruntime-node providers; they are NOT the app's browser paths (onnxruntime-web 'wasm' and 'webgpu')
//
// Usage: npm run bench:inference -- --smoke                    (batch 1 and 2, few repetitions; nothing is written unless --out)
//        npm run bench:inference -- --out <new-file.json>       (full run; requires AC power unless --allow-battery)
//        npm run bench:inference -- --diagnose-dml --out <new-file.json>   (DirectML NVIDIA small-batch diagnostic, separate report)
// Options: --cpu-threads 4,8,16   intra-op thread counts for the CPU configurations (default 4,8,16)
//          --runs N --seed S      N independent runs per configuration; run r rotates the configuration order and shuffles each
//                                 configuration's batch order with a generator seeded from S (every order is recorded)
//          --md <new-file.md>     also write a Markdown summary (never overwrites)
//
// Two phases, each configuration in its own child process:
//   gate:   the Phase 0 gate child (inference-support.mjs runGateChild) with verbose logging, batch 1 on every position.
//           A configuration is timed only if it ran, matched CPU ONNX Runtime under TOLERANCE, placed no node on the CPU
//           other than the two known shape nodes, and did its GPU work on the expected adapter
//   timing: logging at warning level, so verbose logging cannot slow it down. Model read, session creation and the first run
//           at each batch size are timed separately; then warm-up, gc(), and measured runs of `await session.run(feeds)`.
//           The awaited run returns outputs already copied to the CPU, so it includes GPU completion and readback.
//           Outputs of the first and last run at each batch size are checked against the CPU batch-1 reference
// Inputs are encoded once per process, outside every timed region, and are byte-identical across configurations (sha256 checked)

import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { cpus, totalmem } from 'node:os';
import { fileURLToPath } from 'node:url';

import {
  KNOWN_CPU_SHAPE_NODES,
  MODEL_PATH,
  PINNED_SHA256,
  ROOT,
  TOLERANCE,
  compareOutputs,
  describePlacement,
  encodePositions,
  gitRevision,
  identifyAdapter,
  loadLibrary,
  loadOrt,
  parseLog,
  parseOutArg,
  parsePathArg,
  planesSha256,
  powershell,
  readGpuCounters,
  runGateChild,
  sessionOptions,
  sha256,
  spawnNodeChild,
  verifyModel,
  writeResult,
} from './inference-support.mjs';

const SCRIPT = fileURLToPath(import.meta.url);
const INPUT_SIZE = 112 * 64;
const POLICY = 1858;
const NVIDIA = 'NVIDIA GeForce RTX 5060 Laptop GPU';
const INTEL = 'Intel(R) Graphics';
// The adapter must account for at least this share of the process's GPU engine time (WebGPU's Dawn touches every adapter)
const MIN_DOMINANT_SHARE = 0.9;

const FULL = Object.freeze({
  batchSizes: [1, 2, 4, 8, 16, 32, 64, 128],
  schedule: (b) => (b <= 16 ? { warmup: 20, reps: 50 } : { warmup: 10, reps: 30 }),
  timingTimeoutMs: 45 * 60_000,
});
const SMOKE = Object.freeze({ batchSizes: [1, 2], schedule: () => ({ warmup: 2, reps: 3 }), timingTimeoutMs: 5 * 60_000 });
const GATE_TIMEOUT_MS = 180_000;

// Three lc0 reference positions plus five seeded random-play positions; batches tile them in order
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const NAMED_POSITIONS = [
  { name: 'start position', startFen: START, moves: [] },
  { name: 'Ruy Lopez (full 8-position history)', startFen: START, moves: 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6'.split(' ') },
  { name: 'middlegame', startFen: 'r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8', moves: [] },
];

async function benchPositions() {
  const { ChessState, createRng } = await loadLibrary();
  const random = [];
  for (let k = 0; k < 5; k++) {
    const seed = 565 + k;
    const plies = 12 + 6 * k;
    const rng = createRng(seed);
    let state = ChessState.fromFen(START);
    const moves = [];
    while (moves.length < plies && state.status().kind === 'ongoing') {
      const legal = state.legalMoveIds();
      const move = legal[Math.floor(rng() * legal.length)];
      moves.push(move);
      state = state.play(move);
    }
    random.push({ name: `random play, seed ${seed}, ${moves.length} plies`, startFen: START, moves });
  }
  return [...NAMED_POSITIONS, ...random];
}

function configurations(cpuThreads) {
  return [
    ...cpuThreads.map((t) => ({ id: `node-cpu-t${t}`, label: `Node CPU, ${t} intra-op threads`, provider: { name: 'cpu' }, intraOpNumThreads: t, expect: 'cpu' })),
    { id: 'node-dml-intel', label: 'Node DirectML, deviceId 0', provider: { name: 'dml', deviceId: 0 }, expect: INTEL },
    { id: 'node-dml-nvidia', label: 'Node DirectML, deviceId 1', provider: { name: 'dml', deviceId: 1 }, expect: NVIDIA },
    { id: 'node-webgpu-nvidia', label: 'Node WebGPU, automatic adapter', provider: { name: 'webgpu' }, expect: NVIDIA },
  ];
}

// ---------------------------------------------------------------- statistics

function quantile(sorted, p) {
  const h = (sorted.length - 1) * p;
  const lo = Math.floor(h);
  return sorted[lo] + (h - lo) * ((sorted[Math.ceil(h)] ?? sorted[lo]) - sorted[lo]);
}

function statistics(samples, batch) {
  const sorted = [...samples].sort((a, b) => a - b);
  const n = sorted.length;
  const mean = sorted.reduce((s, x) => s + x, 0) / n;
  const sd = Math.sqrt(sorted.reduce((s, x) => s + (x - mean) ** 2, 0) / Math.max(1, n - 1));
  const median = quantile(sorted, 0.5);
  return {
    n,
    medianMs: median,
    p10Ms: quantile(sorted, 0.1),
    p90Ms: quantile(sorted, 0.9),
    meanMs: mean,
    sdMs: sd,
    cv: sd / mean,
    minMs: sorted[0],
    maxMs: sorted[n - 1],
    msPerPosition: median / batch,
    positionsPerSecond: (1000 * batch) / median,
  };
}

// ---------------------------------------------------------------- timing child

async function readStdinJson() {
  let text = '';
  for await (const chunk of process.stdin) text += chunk;
  return JSON.parse(text);
}

function outputRows(result, batch, positions) {
  const policy = result['/output/policy'].data;
  const wdl = result['/output/wdl'].data;
  const mlh = result['/output/mlh'].data;
  return Array.from({ length: batch }, (_, i) => ({
    policy: policy.subarray(i * POLICY, (i + 1) * POLICY),
    wdl: wdl.subarray(3 * i, 3 * i + 3),
    mlh: mlh.subarray(i, i + 1),
    legal: positions[i % positions.length].legal,
  }));
}

function checkBatch(result, batch, positions, reference) {
  const dims = ['/output/policy', '/output/wdl', '/output/mlh'].map((name) => result[name].dims.join('x'));
  const shapeOk = dims.join() === [`${batch}x${POLICY}`, `${batch}x3`, `${batch}x1`].join();
  if (!shapeOk) return { pass: false, dims };
  const comparison = compareOutputs(Array.from({ length: batch }, (_, i) => reference[i % reference.length]), outputRows(result, batch, positions));
  return { ...comparison, dims };
}

async function runTimingChild({ config, positionSpecs, reference, batchSizes, schedule, extraSessionOptions, mismatchProbeBatch }) {
  const now = () => performance.now();
  const out = { config, pid: process.pid, steps: {}, batches: [] };
  try {
    const ort = loadOrt();
    ort.env.logLevel = 'warning';
    out.ortVersion = ort.env.versions?.node ?? null;
    out.gcExposed = typeof globalThis.gc === 'function';

    let t = now();
    const bytes = readFileSync(MODEL_PATH);
    out.modelReadMs = now() - t;
    out.modelSha256 = sha256(bytes);
    if (out.modelSha256 !== PINNED_SHA256) throw new Error(`model sha256 ${out.modelSha256} is not the pinned candidate`);

    t = now();
    const positions = await encodePositions(positionSpecs);
    out.encodeMs = now() - t;
    out.planesSha256 = positions.map((p) => planesSha256(p.planes));

    const options = { ...sessionOptions(config), ...(extraSessionOptions ?? {}) };
    out.sessionOptions = options;
    t = now();
    const session = await ort.InferenceSession.create(bytes, options);
    out.sessionCreateMs = now() - t;
    out.steps.session = { ok: true };
    const input = session.inputNames[0];
    // The input shape as the session reports it; a free-dimension override that took effect would show a fixed batch here
    out.inputShape = session.inputMetadata?.[0]?.shape ?? null;

    for (const batch of batchSizes) {
      const { warmup, reps } = schedule[batch];
      const entry = { batch, warmup, reps };
      out.batches.push(entry);
      try {
        // Built and wrapped once per batch size, outside every timed region
        const planes = new Float32Array(batch * INPUT_SIZE);
        for (let i = 0; i < batch; i++) planes.set(positions[i % positions.length].planes, i * INPUT_SIZE);
        entry.planesSha256 = planesSha256(planes);
        const feeds = { [input]: new ort.Tensor('float32', planes, [batch, 112, 8, 8]) };

        t = now();
        let result = await session.run(feeds);
        entry.firstRunMs = now() - t;
        entry.firstRunCheck = checkBatch(result, batch, positions, reference);

        for (let w = 0; w < warmup; w++) await session.run(feeds);
        globalThis.gc?.();
        const samples = [];
        for (let r = 0; r < reps; r++) {
          t = now();
          result = await session.run(feeds);
          samples.push(now() - t);
        }
        entry.lastRunCheck = checkBatch(result, batch, positions, reference);
        entry.samplesMs = samples;
        entry.stats = statistics(samples, batch);
      } catch (error) {
        entry.error = String(error?.message ?? error);
      }
    }
    // After all timing: does the session still accept a different batch size? An enforced free-dimension override should refuse it
    if (mismatchProbeBatch !== undefined) {
      const planes = new Float32Array(mismatchProbeBatch * INPUT_SIZE);
      for (let i = 0; i < mismatchProbeBatch; i++) planes.set(positions[i % positions.length].planes, i * INPUT_SIZE);
      try {
        await session.run({ [input]: new ort.Tensor('float32', planes, [mismatchProbeBatch, 112, 8, 8]) });
        out.mismatchProbe = { batch: mismatchProbeBatch, accepted: true };
      } catch (error) {
        out.mismatchProbe = { batch: mismatchProbeBatch, accepted: false, error: String(error?.message ?? error).slice(0, 400) };
      }
    }
    out.gpuCounters = config.provider.name === 'cpu' ? null : readGpuCounters(process.pid);
    await session.release();
  } catch (error) {
    out.steps.fatal = { ok: false, error: String(error?.stack ?? error) };
  }
  return out;
}

// ---------------------------------------------------------------- parent

function hostInfo() {
  const info = { node: process.version, platform: `${process.platform}-${process.arch}`, logicalCpus: cpus().length, totalMemGiB: +(totalmem() / 2 ** 30).toFixed(1) };
  try {
    const text = powershell(
      [
        '$c = Get-CimInstance Win32_Processor | Select-Object -First 1',
        '$o = Get-CimInstance Win32_OperatingSystem',
        '$g = Get-CimInstance Win32_VideoController | ForEach-Object { @{ name = $_.Name; driver = $_.DriverVersion } }',
        '@{ cpu = $c.Name; cores = $c.NumberOfCores; threads = $c.NumberOfLogicalProcessors; os = $o.Caption + " " + $o.Version; gpus = @($g) } | ConvertTo-Json -Compress -Depth 4',
      ].join('\n'),
    );
    Object.assign(info, JSON.parse(text));
  } catch (error) {
    info.error = String(error?.message ?? error);
  }
  return info;
}

function powerState() {
  try {
    const text = powershell(
      [
        'Add-Type -AssemblyName System.Windows.Forms',
        '$s = [System.Windows.Forms.SystemInformation]::PowerStatus',
        '$scheme = (powercfg /getactivescheme) -replace "^.*\\(|\\)$", ""',
        '@{ powerLineStatus = $s.PowerLineStatus.ToString(); batteryPercent = [math]::Round($s.BatteryLifePercent * 100); scheme = $scheme } | ConvertTo-Json -Compress',
      ].join('\n'),
    );
    return { at: new Date().toISOString(), ...JSON.parse(text) };
  } catch (error) {
    return { at: new Date().toISOString(), error: String(error?.message ?? error) };
  }
}

async function nvidiaSmi() {
  const fields = 'name,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,power.draw,temperature.gpu';
  const { execFileSync } = await import('node:child_process');
  try {
    const text = execFileSync('nvidia-smi', [`--query-gpu=${fields}`, '--format=csv,noheader'], { encoding: 'utf8', timeout: 30_000 }).trim();
    return { at: new Date().toISOString(), ...Object.fromEntries(fields.split(',').map((f, i) => [f, text.split(', ')[i]])) };
  } catch (error) {
    return { at: new Date().toISOString(), error: String(error?.message ?? error) };
  }
}

function gateVerdict(config, gate, parsed, referenceRows, expectedPlanes) {
  const steps = gate.result?.steps;
  const reasons = [];
  if (!steps?.session?.ok) reasons.push(`session failed: ${steps?.session?.error ?? `exit ${gate.exitCode}${gate.signal ? ` ${gate.signal}` : ''}`}`);
  else if (!steps?.inference?.ok) reasons.push(`inference failed: ${steps?.inference?.error ?? 'unknown'}`);
  const planes = gate.result?.positions?.map((p) => p.planesSha256) ?? [];
  if (steps?.inference?.ok && planes.join() !== expectedPlanes.join()) reasons.push('input planes differ from the parent encoding');

  const placement = describePlacement(config.provider.name, parsed.placements);
  if (config.provider.name !== 'cpu') {
    if (!placement.counts) reasons.push(`node placement ${placement.status}`);
    else if (!placement.onlyKnownShapeNodesOnCpu) reasons.push(`unexpected CPU nodes: ${placement.cpuNodes.join(', ')}`);
  }
  const adapter = config.provider.name === 'cpu' ? { status: 'cpu' } : identifyAdapter(gate.result?.gpuCounters, parsed.devices);
  if (config.expect !== 'cpu' && !(adapter.dominant === config.expect && adapter.dominantShare >= MIN_DOMINANT_SHARE)) {
    reasons.push(`adapter is ${adapter.dominant ?? adapter.status}, expected ${config.expect}`);
  }
  const rows = gate.result?.positions?.map((p) => ({ policy: p.policy.data, wdl: p.wdl.data, mlh: p.mlh.data, legal: p.legal }));
  const comparison = rows && referenceRows ? compareOutputs(referenceRows, rows) : null;
  if (referenceRows && rows && !comparison.pass) reasons.push('outputs differ from CPU ONNX Runtime beyond tolerance');
  return { pass: reasons.length === 0, reasons, placement, adapter, comparisonToCpuBatch1: comparison, webgpu: config.provider.name === 'webgpu' ? parsed.webgpu : undefined };
}

// nvidia-smi sampling while a child runs: clocks and P-state are recorded, never controlled
function startClockSampler(intervalMs = 250) {
  const fields = 'timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu';
  const lines = [];
  let error = null;
  let child;
  try {
    child = spawn('nvidia-smi', [`--query-gpu=${fields}`, '--format=csv,noheader,nounits', `-lms`, String(intervalMs)], { windowsHide: true });
    let buffer = '';
    child.stdout.on('data', (chunk) => {
      buffer += chunk;
      const parts = buffer.split(/\r?\n/);
      buffer = parts.pop();
      lines.push(...parts.filter((l) => l.trim() !== ''));
    });
    child.on('error', (e) => (error = String(e?.message ?? e)));
  } catch (e) {
    error = String(e?.message ?? e);
  }
  return {
    stop() {
      child?.kill();
      const samples = lines.map((l) => {
        const [timestamp, pstate, sm, mem, power, temp, util] = l.split(',').map((x) => x.trim());
        return { timestamp, pstate, smMHz: Number(sm), memMHz: Number(mem), powerW: Number(power), tempC: Number(temp), utilPct: Number(util) };
      });
      const pick = (key) => samples.map((s) => s[key]).filter(Number.isFinite).sort((a, b) => a - b);
      const summary = (key) => {
        const v = pick(key);
        return v.length ? { min: v[0], median: quantile(v, 0.5), max: v[v.length - 1] } : null;
      };
      const pstates = {};
      for (const s of samples) pstates[s.pstate] = (pstates[s.pstate] ?? 0) + 1;
      return {
        intervalMs,
        error,
        n: samples.length,
        smMHz: summary('smMHz'),
        memMHz: summary('memMHz'),
        powerW: summary('powerW'),
        tempC: summary('tempC'),
        utilPct: summary('utilPct'),
        pstates,
        note: 'sampled over the whole child process, including session creation, warm-up and the first run at each batch size',
        samples,
      };
    },
  };
}

function shuffled(values, rng) {
  const out = [...values];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function parseIntArg(argv, flag, fallback) {
  const index = argv.indexOf(flag);
  if (index < 0) return fallback;
  const value = Number(argv[index + 1]);
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${flag} needs a nonnegative integer`);
  return value;
}

function parseCpuThreads(argv, fallback) {
  const threadsArg = argv.indexOf('--cpu-threads');
  const threadsValue = threadsArg > 0 ? argv[threadsArg + 1] : fallback;
  if (threadsValue === undefined || threadsValue.startsWith('--')) throw new Error('--cpu-threads needs a comma-separated list, e.g. 4,8,16');
  const cpuThreads = threadsValue.split(',').map(Number);
  if (!cpuThreads.every((t) => Number.isSafeInteger(t) && t > 0)) throw new Error('--cpu-threads must be positive integers, e.g. 4,8,16');
  return cpuThreads;
}

function provenance() {
  return {
    host: hostInfo(),
    model: verifyModel(),
    git: gitRevision(),
    scripts: Object.fromEntries(
      ['scripts/bench-inference.mjs', 'scripts/inference-support.mjs', 'scripts/probe-inference.mjs', 'package.json', 'package-lock.json'].map((f) => [
        f,
        sha256(readFileSync(`${ROOT}/${f}`)),
      ]),
    ),
  };
}

const rowsOf = (gate) => gate.result.positions.map((p) => ({ policy: p.policy.data, wdl: p.wdl.data, mlh: p.mlh.data, legal: p.legal }));

/** Runs every configuration's gate; the first CPU configuration that runs becomes the reference */
async function runGates(configs, positionSpecs, expectedPlanes) {
  const gates = {};
  let referenceRows = null;
  let referenceId = null;
  let devices = [];
  for (const config of configs) {
    process.stdout.write(`gate ${config.id} … `);
    const gate = await spawnNodeChild(SCRIPT, ['--gate'], { stdin: { config, positionSpecs }, timeoutMs: GATE_TIMEOUT_MS });
    const parsed = parseLog(gate.log);
    if (parsed.devices.length > 0 && devices.length === 0) devices = parsed.devices;
    if (referenceRows === null && config.provider.name === 'cpu' && gate.result?.steps?.inference?.ok) {
      referenceRows = rowsOf(gate);
      referenceId = config.id;
      gates[config.id] = { ...gateVerdict(config, gate, parsed, null, expectedPlanes), role: 'reference', ortVersion: gate.result.ortVersion };
    } else {
      gates[config.id] = { ...gateVerdict(config, gate, parsed, referenceRows, expectedPlanes), ortVersion: gate.result?.ortVersion ?? null };
      if (referenceRows === null) gates[config.id] = { ...gates[config.id], pass: false, reasons: [...gates[config.id].reasons, 'no CPU reference available'] };
    }
    console.log(gates[config.id].pass ? 'pass' : `FAIL (${gates[config.id].reasons.join('; ')})`);
  }
  return { gates, referenceRows, referenceId, devices };
}

/** One timing child with power, nvidia-smi snapshots and clock sampling around it; returns the validated run record */
async function timedRun({ config, positionSpecs, referenceRows, batchSizes, schedule, timeoutMs, devices, model, expectedPlanes, extraSessionOptions, mismatchProbeBatch }) {
  const record = { powerBefore: powerState(), nvidiaBefore: await nvidiaSmi() };
  const sampler = startClockSampler();
  const timing = await spawnNodeChild(SCRIPT, ['--time'], {
    stdin: { config, positionSpecs, reference: referenceRows, batchSizes, schedule, extraSessionOptions, mismatchProbeBatch },
    timeoutMs,
    nodeArgs: ['--expose-gc'],
  });
  record.gpuClocks = sampler.stop();
  record.nvidiaAfter = await nvidiaSmi();
  record.powerAfter = powerState();
  const t = timing.result;
  if (!t) {
    record.failure = `timing child produced no result (exit ${timing.exitCode}${timing.signal ? `, ${timing.signal}` : ''}${timing.timedOut ? ', timed out' : ''})`;
    record.batches = [];
    return record;
  }
  record.timingAdapter = config.provider.name === 'cpu' ? { status: 'cpu' } : identifyAdapter(t.gpuCounters, devices);
  record.device = config.provider.name === 'cpu' ? 'CPU' : record.timingAdapter.dominant ?? record.timingAdapter.status;
  const adapterOk = config.expect === 'cpu' || (record.timingAdapter.dominant === config.expect && record.timingAdapter.dominantShare >= MIN_DOMINANT_SHARE);
  Object.assign(record, {
    modelSha256: t.modelSha256 ?? null,
    modelMatches: t.modelSha256 === model.sha256,
    ortVersion: t.ortVersion,
    gcExposed: t.gcExposed,
    sessionOptions: t.sessionOptions,
    inputShape: t.inputShape ?? null,
    mismatchProbe: t.mismatchProbe,
    modelReadMs: t.modelReadMs,
    encodeMs: t.encodeMs,
    sessionCreateMs: t.sessionCreateMs,
    planesMatch: t.planesSha256?.join() === expectedPlanes.join(),
    fatal: t.steps?.fatal ?? null,
    adapterMatchesGate: adapterOk,
    acVerified: record.powerBefore.powerLineStatus === 'Online' && record.powerAfter.powerLineStatus === 'Online',
  });
  record.batches = t.batches.map((b) => {
    const invalidReasons = [];
    if (!b.stats) invalidReasons.push(b.error ?? 'no timing samples');
    if (b.firstRunCheck?.pass !== true) invalidReasons.push('first-run outputs failed the CPU check');
    if (b.lastRunCheck?.pass !== true) invalidReasons.push('last-run outputs failed the CPU check');
    if (!adapterOk) invalidReasons.push(`adapter ${record.timingAdapter.dominant ?? record.timingAdapter.status} is not ${config.expect}`);
    if (!record.planesMatch) invalidReasons.push('input planes differ from the parent encoding');
    if (!record.modelMatches) invalidReasons.push('timing child model sha256 differs');
    return { ...b, valid: invalidReasons.length === 0, invalidReasons };
  });
  if (t.steps?.fatal) record.failure = t.steps.fatal.error.split('\n')[0];
  return record;
}

/** Median of run medians and the run-to-run spread, per batch size; a batch size is valid only if every run of it is */
function aggregate(runs, batchSizes, expectedRuns) {
  return [...batchSizes]
    .sort((a, b) => a - b)
    .map((batch) => {
      const entries = runs.map((run) => run.batches.find((b) => b.batch === batch)).filter(Boolean);
      const valid = entries.filter((b) => b.valid);
      const medians = valid.map((b) => b.stats.medianMs);
      const sorted = [...medians].sort((a, b) => a - b);
      const pooled = valid.flatMap((b) => b.samplesMs).sort((a, b) => a - b);
      const median = sorted.length ? quantile(sorted, 0.5) : null;
      return {
        batch,
        validRuns: valid.length,
        expectedRuns,
        valid: valid.length === expectedRuns && entries.length === expectedRuns,
        runMediansMs: entries.map((b) => (b.valid ? b.stats.medianMs : null)),
        medianOfRunMediansMs: median,
        minRunMedianMs: sorted[0] ?? null,
        maxRunMedianMs: sorted.at(-1) ?? null,
        spreadPct: median ? (100 * (sorted.at(-1) - sorted[0])) / median : null,
        pooledP10Ms: pooled.length ? quantile(pooled, 0.1) : null,
        pooledP90Ms: pooled.length ? quantile(pooled, 0.9) : null,
        msPerPosition: median ? median / batch : null,
        positionsPerSecond: median ? (1000 * batch) / median : null,
        firstRunMs: entries.map((b) => b.firstRunMs ?? null),
      };
    });
}

function formatAggregateTable(rows) {
  const lines = ['configuration | device | B | median of run medians ms | run medians min–max | spread % | pooled p10–p90 ms | ms/position | positions/s | valid runs'];
  for (const r of rows) {
    for (const a of r.aggregate ?? []) {
      if (a.medianOfRunMediansMs === null) {
        lines.push(`${r.id} | ${r.device} | ${a.batch} | FAILED | | | | | | ${a.validRuns}/${a.expectedRuns}`);
        continue;
      }
      lines.push(
        [
          r.id,
          r.device,
          a.batch,
          a.medianOfRunMediansMs.toFixed(3),
          `${a.minRunMedianMs.toFixed(3)}–${a.maxRunMedianMs.toFixed(3)}`,
          a.spreadPct.toFixed(1),
          `${a.pooledP10Ms.toFixed(3)}–${a.pooledP90Ms.toFixed(3)}`,
          a.msPerPosition.toFixed(4),
          a.positionsPerSecond.toFixed(1),
          `${a.validRuns}/${a.expectedRuns}${a.valid ? '' : ' INVALID'}`,
        ].join(' | '),
      );
    }
  }
  return lines.join('\n');
}

const DISCLOSURES = [
  `Both GPU providers keep two shape nodes on CPUExecutionProvider (ONNX Runtime's own choice): ${KNOWN_CPU_SHAPE_NODES.join(', ')}. GPU timings include them; no configuration is fully GPU-resident`,
  'Strict no-CPU-fallback mode (session.disable_cpu_ep_fallback=1) refuses both GPU providers because of these two nodes (Phase 0 probe)',
  'Node WebGPU adapter selection is automatic (high-performance); it is not selectable through onnxruntime-node, so there is no Node WebGPU Intel configuration',
  'These are onnxruntime-node providers, not the browser app (onnxruntime-web wasm with at most 4 threads, and browser WebGPU); no browser result is claimed',
  `The model is the validated local candidate ${PINNED_SHA256}, not the models.json entry`,
  'Every (run, configuration, batch size) uses a fresh process and session. A DirectML session reused across batch sizes is fast only for the first batch size it runs, so the single-run report MILESTONE2_INFERENCE_BENCH_2026-11-17.json (one session per configuration, ascending batch sizes) overstates DirectML latency for B ≥ 2',
];

function markdownSummary(report) {
  const configs = report.rows;
  const cell = (r, batch) => {
    const a = r.aggregate?.find((x) => x.batch === batch);
    if (!a || a.medianOfRunMediansMs === null) return 'failed';
    return `${a.medianOfRunMediansMs.toFixed(2)} ms (±${(a.spreadPct / 2).toFixed(0)}%) · ${a.positionsPerSecond.toFixed(0)}/s${a.valid ? '' : ' ⚠'}`;
  };
  const power = configs.flatMap((r) => r.runs ?? []).every((run) => run.acVerified);
  const lines = [
    `# ${report.benchmark}`,
    '',
    `${report.smoke ? '**SMOKE RUN — not a measurement.** ' : ''}Stamp ${report.stamp} · ${report.method.runs} independent runs per configuration · seed ${report.method.seed} · git ${report.git.head?.slice(0, 7)}${report.git.dirty ? ' (dirty; script hashes in the JSON)' : ''} · ONNX Runtime ${report.ortVersion} (Node) · ${power ? 'AC power verified before and after every run' : '**AC power NOT verified for every run**'}`,
    '',
    `Host: ${report.host.cpu}, ${report.host.gpus?.map((g) => `${g.name} (driver ${g.driver})`).join(', ')}, ${report.host.os}. Model sha256 \`${report.model.sha256}\`.`,
    '',
    'Each cell: median of the per-run medians of `await session.run(feeds)`, ± half the min–max range of the run medians as a percentage of that median, and positions per second from the median of medians.',
    '',
    `| B | ${configs.map((r) => `${r.id}<br>${r.device}`).join(' | ')} |`,
    `|---|${configs.map(() => '---').join('|')}|`,
    ...report.method.batchSizes
      .slice()
      .sort((a, b) => a - b)
      .map((b) => `| ${b} | ${configs.map((r) => cell(r, b)).join(' | ')} |`),
    '',
    'Limitations',
    '',
    ...report.disclosures.map((d) => `- ${d}`),
    `- Clocks were not pinned. nvidia-smi was sampled every ${report.rows[0]?.runs?.[0]?.gpuClocks?.intervalMs ?? 250} ms during each run (JSON \`gpuClocks\`); Intel GPU clocks were not recorded`,
    `- Power plan: ${report.power.start.scheme ?? 'unknown'}. ${report.method.runs} runs per configuration in one session on one machine; spread is run-to-run, not machine-to-machine`,
    '- Timings include ONNX Runtime input upload and output readback; they exclude model loading, session creation, input encoding, policy softmax and search',
    '',
    `Raw samples, run order, gates, placements, adapters and clock samples: \`${report.jsonName}\``,
  ];
  return lines.join('\n') + '\n';
}

async function main() {
  const argv = process.argv;
  const smoke = argv.includes('--smoke');
  const outPath = parseOutArg(argv);
  const mdPath = parsePathArg(argv, '--md');
  if (!smoke && !outPath) throw new Error('A full run needs --out <new-file.json>; use --smoke for a quick check');
  if (mdPath && !outPath) throw new Error('--md needs --out, since the summary points to the JSON report');
  const cpuThreads = parseCpuThreads(argv, '4,8,16');
  const runsCount = parseIntArg(argv, '--runs', 1);
  const seed = parseIntArg(argv, '--seed', 20261117);
  if (runsCount < 1) throw new Error('--runs must be at least 1');
  const mode = smoke ? SMOKE : FULL;

  const startPower = powerState();
  if (!smoke && startPower.powerLineStatus !== 'Online' && !argv.includes('--allow-battery')) {
    throw new Error(`Full runs need AC power (PowerLineStatus is ${startPower.powerLineStatus ?? 'unknown'}); pass --allow-battery to override`);
  }
  const { createRng } = await loadLibrary();
  const prov = provenance();
  const positionSpecs = await benchPositions();
  const expectedPlanes = (await encodePositions(positionSpecs)).map((p) => planesSha256(p.planes));
  const schedule = Object.fromEntries(mode.batchSizes.map((b) => [b, mode.schedule(b)]));
  const configs = configurations(cpuThreads);
  console.log(
    `${smoke ? 'SMOKE' : 'FULL'} run · ${runsCount} run(s) · seed ${seed} · model ${prov.model.sha256.slice(0, 12)}… · git ${prov.git.head?.slice(0, 7)}${prov.git.dirty ? ' (dirty)' : ''} · power ${startPower.powerLineStatus}`,
  );

  const { gates, referenceRows, referenceId, devices } = await runGates(configs, positionSpecs, expectedPlanes);
  const timed = configs.filter((c) => gates[c.id].pass);
  const rows = configs.map((config) => ({
    id: config.id,
    label: config.label,
    provider: config.provider,
    intraOpNumThreads: config.intraOpNumThreads ?? 'default (not set)',
    expect: config.expect,
    gate: gates[config.id],
    skipped: gates[config.id].pass ? undefined : `not timed: gate failed (${gates[config.id].reasons.join('; ')})`,
    device: 'n/a',
    runs: [],
  }));
  const byId = Object.fromEntries(rows.map((r) => [r.id, r]));

  // Run r rotates the configuration order by r·⌊n/runs⌋, and shuffles each configuration's batch order with seed + 1000·r + its index
  const shift = Math.max(1, Math.floor(timed.length / runsCount));
  const runOrder = [];
  for (let run = 0; run < runsCount; run++) {
    const k = (run * shift) % Math.max(1, timed.length);
    const order = [...timed.slice(k), ...timed.slice(0, k)];
    runOrder.push(order.map((c) => c.id));
    for (const [position, config] of order.entries()) {
      const rngSeed = seed + 1000 * run + configs.indexOf(config);
      const batchOrder = shuffled(mode.batchSizes, createRng(rngSeed));
      process.stdout.write(`run ${run + 1}/${runsCount} · ${config.id} · B order ${batchOrder.join(',')} … `);
      // One fresh process and session per batch size: a DirectML session is fast only for the first batch size it runs
      // (smoke run of 2026-11-17, examined separately by --diagnose-dml), so a shared session would time the batch order
      const children = [];
      for (const batch of batchOrder) {
        children.push(
          await timedRun({ config, positionSpecs, referenceRows, batchSizes: [batch], schedule, timeoutMs: mode.timingTimeoutMs, devices, model: prov.model, expectedPlanes }),
        );
      }
      const record = {
        children: children.map(({ batches, ...rest }) => ({ batch: batches[0]?.batch ?? null, ...rest })),
        batches: children.flatMap((c) => c.batches),
        device: children.find((c) => c.device)?.device,
        ortVersion: children.find((c) => c.ortVersion)?.ortVersion,
        acVerified: children.every((c) => c.acVerified),
        failure: children.map((c) => c.failure).filter(Boolean).join('; ') || undefined,
      };
      const row = byId[config.id];
      row.runs.push({ run, position, rngSeed, batchOrder, ...record });
      if (record.device) row.device = record.device;
      console.log(record.failure ? `FAILED: ${record.failure}` : `${record.batches.filter((b) => b.valid).length}/${record.batches.length} valid${record.acVerified ? '' : ' (AC not verified)'}`);
    }
  }
  for (const row of rows) if (!row.skipped) row.aggregate = aggregate(row.runs, mode.batchSizes, runsCount);

  const report = {
    benchmark: 'Milestone 2 full-network ONNX Runtime inference, repeated runs (Node)',
    smoke,
    stamp: new Date().toISOString(),
    jsonName: outPath ? outPath.split(/[\\/]/).pop() : null,
    ...prov,
    power: { start: startPower, end: powerState() },
    ortVersion: rows.flatMap((r) => r.runs).find((run) => run.ortVersion)?.ortVersion ?? null,
    method: {
      runs: runsCount,
      seed,
      runOrder,
      orderRule: 'run r rotates the configuration order by r·max(1, ⌊n/runs⌋); each (run, configuration) shuffles batch sizes (Fisher–Yates) with createRng(seed + 1000·r + configuration index)',
      timer: 'performance.now() around `await session.run(feeds)`, one call in flight; outputs are returned on the CPU, so each sample includes GPU completion and readback',
      excludedFromSteadyState: ['model file read', 'input encoding', 'session creation', 'tensor construction', 'the first run at each batch size'],
      schedule,
      batchSizes: mode.batchSizes,
      gcBetweenWarmupAndMeasurement: true,
      quantiles: 'linear interpolation between order statistics',
      aggregate: 'median of the per-run medians; spread = (max − min run median) / median of medians; pooled p10/p90 over every valid sample of every run',
      process: 'one fresh process and session per (run, configuration, batch size); batch sizes of one (run, configuration) run back to back in the shuffled order',
      positions: positionSpecs,
      batchContents: 'row i of a batch is position i mod 8',
      correctness: 'gate once per configuration at batch 1, then the first and last run at every batch size of every run compared with the CPU batch-1 reference, every value, under the tolerance',
      reference: referenceId,
      tolerance: TOLERANCE,
      minDominantAdapterShare: MIN_DOMINANT_SHARE,
    },
    disclosures: DISCLOSURES,
    rows,
  };

  console.log(`\n${formatAggregateTable(rows)}`);
  console.log(`\nDisclosure: ${report.disclosures[0]}`);
  if (outPath) {
    writeFileSync(outPath, JSON.stringify(report, null, 1), { flag: 'wx' });
    console.log(`\nWrote ${outPath}`);
  }
  if (mdPath) {
    writeFileSync(mdPath, markdownSummary(report), { flag: 'wx' });
    console.log(`Wrote ${mdPath}`);
  }
  const allValid = rows.every((r) => !r.skipped && r.aggregate.every((a) => a.valid));
  if (!allValid) process.exitCode = 2;
}

// ---------------------------------------------------------------- DirectML small-batch diagnostic (separate from the headline)

const DIAG_BATCHES = [1, 2, 4, 16];

async function diagnoseDml() {
  const argv = process.argv;
  const smoke = argv.includes('--smoke');
  const outPath = parseOutArg(argv);
  const mdPath = parsePathArg(argv, '--md');
  if (!smoke && !outPath) throw new Error('A full diagnostic needs --out <new-file.json>');
  const repeats = parseIntArg(argv, '--runs', smoke ? 1 : 3);
  const startPower = powerState();
  if (!smoke && startPower.powerLineStatus !== 'Online' && !argv.includes('--allow-battery')) {
    throw new Error(`Full runs need AC power (PowerLineStatus is ${startPower.powerLineStatus ?? 'unknown'})`);
  }
  const prov = provenance();
  const positionSpecs = await benchPositions();
  const expectedPlanes = (await encodePositions(positionSpecs)).map((p) => planesSha256(p.planes));
  const schedule = Object.fromEntries(DIAG_BATCHES.map((b) => [b, smoke ? { warmup: 2, reps: 3 } : { warmup: 20, reps: 50 }]));
  const cpu = { id: 'node-cpu-t8', label: 'Node CPU, 8 intra-op threads (reference)', provider: { name: 'cpu' }, intraOpNumThreads: 8, expect: 'cpu' };
  const dml = configurations([]).find((c) => c.id === 'node-dml-nvidia');
  console.log(`DirectML NVIDIA diagnostic${smoke ? ' (SMOKE)' : ''} · ${repeats} repeat(s) · git ${prov.git.head?.slice(0, 7)}${prov.git.dirty ? ' (dirty)' : ''} · power ${startPower.powerLineStatus}`);
  const { gates, referenceRows, devices } = await runGates([cpu, dml], positionSpecs, expectedPlanes);
  if (!gates[dml.id].pass) throw new Error(`DirectML NVIDIA gate failed: ${gates[dml.id].reasons.join('; ')}`);

  // Each variant is a list of timing children; per-batch variants use one fresh process and session per batch size
  const variants = [
    { id: 'shared-ascending', description: 'one session, batch sizes 1,2,4,16 in order (as in the original single-run report MILESTONE2_INFERENCE_BENCH_2026-11-17.json)', children: [{ batchSizes: [1, 2, 4, 16] }] },
    { id: 'shared-descending', description: 'one session, batch sizes 16,4,2,1 in order', children: [{ batchSizes: [16, 4, 2, 1] }] },
    { id: 'fresh-per-batch', description: 'a fresh process and session for each batch size, dynamic batch dimension', children: DIAG_BATCHES.map((b) => ({ batchSizes: [b] })) },
    {
      id: 'fresh-per-batch-free-dimension-override',
      description: 'a fresh process and session for each batch size with freeDimensionOverrides { batch: B }; afterwards a run at another batch size probes whether the override took effect',
      children: DIAG_BATCHES.map((b) => ({ batchSizes: [b], extraSessionOptions: { freeDimensionOverrides: { batch: b } }, mismatchProbeBatch: b === 1 ? 2 : 1 })),
    },
  ];
  const results = Object.fromEntries(variants.map((v) => [v.id, { ...v, children: undefined, repeats: [] }]));
  for (let r = 0; r < repeats; r++) {
    const order = [...variants.slice(r % variants.length), ...variants.slice(0, r % variants.length)];
    for (const variant of order) {
      const children = [];
      for (const child of variant.children) {
        process.stdout.write(`repeat ${r + 1}/${repeats} · ${variant.id} · B ${child.batchSizes.join(',')} … `);
        const record = await timedRun({
          config: dml,
          positionSpecs,
          referenceRows,
          batchSizes: child.batchSizes,
          schedule,
          timeoutMs: 10 * 60_000,
          devices,
          model: prov.model,
          expectedPlanes,
          extraSessionOptions: child.extraSessionOptions,
          mismatchProbeBatch: child.mismatchProbeBatch,
        });
        children.push({ ...child, ...record });
        console.log(record.failure ? `FAILED: ${record.failure}` : `${record.batches.filter((b) => b.valid).length}/${record.batches.length} valid`);
      }
      results[variant.id].repeats.push({ repeat: r, orderPosition: order.indexOf(variant), children });
    }
  }
  for (const v of Object.values(results)) {
    // Flatten each repeat's children into one run record per repeat, so aggregate() sees one entry per batch size per repeat
    const runs = v.repeats.map((rep) => ({ batches: rep.children.flatMap((c) => c.batches) }));
    v.aggregate = aggregate(runs, DIAG_BATCHES, repeats);
    v.inputShapes = [...new Set(v.repeats.flatMap((rep) => rep.children.map((c) => JSON.stringify(c.inputShape))))];
    v.mismatchProbes = v.repeats.flatMap((rep) => rep.children.filter((c) => c.mismatchProbe).map((c) => ({ sessionBatch: c.batchSizes[0], ...c.mismatchProbe })));
  }

  const report = {
    benchmark: 'Milestone 2 DirectML NVIDIA small-batch diagnostic (Node; separate from the headline benchmark)',
    smoke,
    stamp: new Date().toISOString(),
    jsonName: outPath ? outPath.split(/[\\/]/).pop() : null,
    ...prov,
    power: { start: startPower, end: powerState() },
    method: { repeats, schedule, batchSizes: DIAG_BATCHES, variantOrder: 'repeat r rotates the variant order by r', reference: cpu.id, tolerance: TOLERANCE },
    gates,
    variants: results,
    disclosures: DISCLOSURES,
  };
  const lines = ['variant | B | median of repeat medians ms | min–max | ms/position | positions/s | valid'];
  for (const v of Object.values(results)) {
    for (const a of v.aggregate) {
      lines.push(
        a.medianOfRunMediansMs === null
          ? `${v.id} | ${a.batch} | FAILED | | | | ${a.validRuns}/${a.expectedRuns}`
          : `${v.id} | ${a.batch} | ${a.medianOfRunMediansMs.toFixed(3)} | ${a.minRunMedianMs.toFixed(3)}–${a.maxRunMedianMs.toFixed(3)} | ${a.msPerPosition.toFixed(4)} | ${a.positionsPerSecond.toFixed(1)} | ${a.validRuns}/${a.expectedRuns}`,
      );
    }
    console.log(`${v.id}: session input shapes ${v.inputShapes.join(' ')}${v.mismatchProbes.length ? `; mismatch probes ${v.mismatchProbes.map((p) => `${p.sessionBatch}→${p.batch} ${p.accepted ? 'accepted' : 'refused'}`).join(', ')}` : ''}`);
  }
  console.log(`\n${lines.join('\n')}`);
  if (outPath) {
    writeFileSync(outPath, JSON.stringify(report, null, 1), { flag: 'wx' });
    console.log(`\nWrote ${outPath}`);
  }
  if (mdPath) {
    const md = [
      `# ${report.benchmark}`,
      '',
      `Stamp ${report.stamp} · ${repeats} repeats per variant · git ${prov.git.head?.slice(0, 7)}${prov.git.dirty ? ' (dirty; script hashes in the JSON)' : ''} · AC power ${[startPower, report.power.end].every((p) => p.powerLineStatus === 'Online') ? 'verified at start and end' : 'NOT verified'}`,
      '',
      '| variant | B | median of repeat medians (ms) | min–max (ms) | positions/s | valid |',
      '|---|---|---|---|---|---|',
      ...Object.values(results).flatMap((v) =>
        v.aggregate.map((a) =>
          a.medianOfRunMediansMs === null
            ? `| ${v.id} | ${a.batch} | failed | | | ${a.validRuns}/${a.expectedRuns} |`
            : `| ${v.id} | ${a.batch} | ${a.medianOfRunMediansMs.toFixed(2)} | ${a.minRunMedianMs.toFixed(2)}–${a.maxRunMedianMs.toFixed(2)} | ${a.positionsPerSecond.toFixed(0)} | ${a.validRuns}/${a.expectedRuns} |`,
        ),
      ),
      '',
      ...Object.values(results).map((v) => `- \`${v.id}\`: ${v.description}. Session input shapes: ${v.inputShapes.join(', ')}${v.mismatchProbes.length ? `. Mismatch probes: ${v.mismatchProbes.map((p) => `${p.sessionBatch}→${p.batch} ${p.accepted ? 'accepted' : 'refused'}`).join(', ')}` : ''}`),
      '',
      `Raw samples: \`${report.jsonName}\``,
    ].join('\n');
    writeFileSync(mdPath, md + '\n', { flag: 'wx' });
    console.log(`Wrote ${mdPath}`);
  }
}

if (process.argv[2] === '--gate') {
  const { config, positionSpecs } = await readStdinJson();
  writeResult(await runGateChild(config, positionSpecs));
} else if (process.argv[2] === '--time') {
  writeResult(await runTimingChild(await readStdinJson()));
} else {
  try {
    if (process.argv.includes('--diagnose-dml')) await diagnoseDml();
    else await main();
  } catch (error) {
    console.error(`bench-inference: ${error instanceof Error ? error.message : error}`);
    process.exitCode = 1;
  }
}
