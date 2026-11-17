// Milestone 2 full-network ONNX Runtime inference benchmark (Node only): the same lc0 model on Node CPU, DirectML and WebGPU
// These are onnxruntime-node providers; they are NOT the app's browser paths (onnxruntime-web 'wasm' and 'webgpu')
//
// Usage: npm run bench:inference -- --smoke                    (batch 1 and 2, few repetitions; nothing is written unless --out)
//        npm run bench:inference -- --out <new-file.json>       (full run; requires AC power unless --allow-battery)
// Options: --cpu-threads 8,24   intra-op thread counts for the CPU configurations (default 8,24)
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

async function runTimingChild({ config, positionSpecs, reference, batchSizes, schedule }) {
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

    const options = sessionOptions(config);
    out.sessionOptions = options;
    t = now();
    const session = await ort.InferenceSession.create(bytes, options);
    out.sessionCreateMs = now() - t;
    out.steps.session = { ok: true };
    const input = session.inputNames[0];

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

function formatTable(rows) {
  const header = ['configuration', 'device', 'B', 'median ms', 'p10 ms', 'p90 ms', 'ms/position', 'positions/s', 'first run ms'];
  const lines = [header.join(' | ')];
  for (const r of rows) {
    for (const b of r.batches) {
      if (!b.stats) {
        lines.push([r.id, r.device, b.batch, `FAILED: ${b.error ?? b.invalidReasons.join('; ')}`, '', '', '', '', ''].join(' | '));
        continue;
      }
      const s = b.stats;
      lines.push(
        [r.id, r.device, b.batch, s.medianMs.toFixed(3), s.p10Ms.toFixed(3), s.p90Ms.toFixed(3), s.msPerPosition.toFixed(4), s.positionsPerSecond.toFixed(1), b.firstRunMs.toFixed(1)]
          .concat(b.valid ? [] : [`INVALID: ${b.invalidReasons.join('; ')}`])
          .join(' | '),
      );
    }
  }
  return lines.join('\n');
}

async function main() {
  const argv = process.argv;
  const smoke = argv.includes('--smoke');
  const outPath = parseOutArg(argv);
  if (!smoke && !outPath) throw new Error('A full run needs --out <new-file.json>; use --smoke for a quick check');
  const threadsArg = argv.indexOf('--cpu-threads');
  const threadsValue = threadsArg > 0 ? argv[threadsArg + 1] : '8,24';
  if (threadsValue === undefined || threadsValue.startsWith('--')) throw new Error('--cpu-threads needs a comma-separated list, e.g. 8,24');
  const cpuThreads = threadsValue.split(',').map(Number);
  if (!cpuThreads.every((t) => Number.isSafeInteger(t) && t > 0)) throw new Error('--cpu-threads must be positive integers, e.g. 8,24');
  const mode = smoke ? SMOKE : FULL;

  const startPower = powerState();
  if (!smoke && startPower.powerLineStatus !== 'Online' && !argv.includes('--allow-battery')) {
    throw new Error(`Full runs need AC power (PowerLineStatus is ${startPower.powerLineStatus ?? 'unknown'}); pass --allow-battery to override`);
  }

  const model = verifyModel();
  const git = gitRevision();
  const scripts = Object.fromEntries(
    ['scripts/bench-inference.mjs', 'scripts/inference-support.mjs', 'scripts/probe-inference.mjs', 'package.json', 'package-lock.json'].map((f) => [
      f,
      sha256(readFileSync(`${ROOT}/${f}`)),
    ]),
  );
  const positionSpecs = await benchPositions();
  const expectedPlanes = (await encodePositions(positionSpecs)).map((p) => planesSha256(p.planes));
  const schedule = Object.fromEntries(mode.batchSizes.map((b) => [b, mode.schedule(b)]));
  const configs = configurations(cpuThreads);
  console.log(`${smoke ? 'SMOKE' : 'FULL'} run · model ${model.sha256} · git ${git.head?.slice(0, 7)}${git.dirty ? ' (dirty)' : ''} · power ${startPower.powerLineStatus}`);

  // Gate phase: the first CPU configuration is the reference; every configuration, including it, must pass its gate
  const gates = {};
  let referenceRows = null;
  let devices = [];
  for (const config of configs) {
    process.stdout.write(`gate ${config.id} … `);
    const gate = await spawnNodeChild(SCRIPT, ['--gate'], { stdin: { config, positionSpecs }, timeoutMs: GATE_TIMEOUT_MS });
    const parsed = parseLog(gate.log);
    if (parsed.devices.length > 0 && devices.length === 0) devices = parsed.devices;
    if (referenceRows === null && config.provider.name === 'cpu' && gate.result?.steps?.inference?.ok) {
      referenceRows = gate.result.positions.map((p) => ({ policy: p.policy.data, wdl: p.wdl.data, mlh: p.mlh.data, legal: p.legal }));
      gates[config.id] = { ...gateVerdict(config, gate, parsed, null, expectedPlanes), role: 'reference', ortVersion: gate.result.ortVersion };
    } else {
      gates[config.id] = { ...gateVerdict(config, gate, parsed, referenceRows, expectedPlanes), ortVersion: gate.result?.ortVersion ?? null };
      if (referenceRows === null) gates[config.id] = { ...gates[config.id], pass: false, reasons: [...gates[config.id].reasons, 'no CPU reference available'] };
    }
    console.log(gates[config.id].pass ? 'pass' : `FAIL (${gates[config.id].reasons.join('; ')})`);
  }

  // Timing phase
  const rows = [];
  for (const config of configs) {
    const gate = gates[config.id];
    const row = { id: config.id, label: config.label, provider: config.provider, intraOpNumThreads: config.intraOpNumThreads ?? 'default (not set)', expect: config.expect, gate };
    rows.push(row);
    if (!gate.pass) {
      row.skipped = `not timed: gate failed (${gate.reasons.join('; ')})`;
      row.batches = [];
      row.device = 'n/a';
      continue;
    }
    process.stdout.write(`time ${config.id} … `);
    row.powerBefore = powerState();
    row.nvidiaBefore = await nvidiaSmi();
    const timing = await spawnNodeChild(SCRIPT, ['--time'], {
      stdin: { config, positionSpecs, reference: referenceRows, batchSizes: mode.batchSizes, schedule },
      timeoutMs: mode.timingTimeoutMs,
      nodeArgs: ['--expose-gc'],
    });
    row.nvidiaAfter = await nvidiaSmi();
    row.powerAfter = powerState();
    const t = timing.result;
    if (!t) {
      row.failure = `timing child produced no result (exit ${timing.exitCode}${timing.signal ? `, ${timing.signal}` : ''}${timing.timedOut ? ', timed out' : ''})`;
      row.batches = [];
      row.device = 'n/a';
      console.log(`FAILED: ${row.failure}`);
      continue;
    }
    row.timingAdapter = config.provider.name === 'cpu' ? { status: 'cpu' } : identifyAdapter(t.gpuCounters, devices);
    row.device = config.provider.name === 'cpu' ? 'CPU' : row.timingAdapter.dominant ?? row.timingAdapter.status;
    const adapterOk = config.expect === 'cpu' || (row.timingAdapter.dominant === config.expect && row.timingAdapter.dominantShare >= MIN_DOMINANT_SHARE);
    Object.assign(row, {
      modelSha256: t.modelSha256 ?? null,
      modelMatches: t.modelSha256 === model.sha256,
      ortVersion: t.ortVersion,
      gcExposed: t.gcExposed,
      sessionOptions: t.sessionOptions,
      modelReadMs: t.modelReadMs,
      encodeMs: t.encodeMs,
      sessionCreateMs: t.sessionCreateMs,
      planesMatch: t.planesSha256?.join() === expectedPlanes.join(),
      fatal: t.steps?.fatal ?? null,
      adapterMatchesGate: adapterOk,
    });
    row.batches = t.batches.map((b) => {
      const invalidReasons = [];
      if (!b.stats) invalidReasons.push(b.error ?? 'no timing samples');
      if (b.firstRunCheck?.pass !== true) invalidReasons.push('first-run outputs failed the CPU check');
      if (b.lastRunCheck?.pass !== true) invalidReasons.push('last-run outputs failed the CPU check');
      if (!adapterOk) invalidReasons.push(`adapter ${row.timingAdapter.dominant ?? row.timingAdapter.status} is not ${config.expect}`);
      if (!row.planesMatch) invalidReasons.push('input planes differ from the parent encoding');
      if (!row.modelMatches) invalidReasons.push('timing child model sha256 differs');
      return { ...b, valid: invalidReasons.length === 0, invalidReasons };
    });
    console.log(row.fatal ? `FAILED: ${row.fatal.error.split('\n')[0]}` : `${row.batches.filter((b) => b.valid).length}/${row.batches.length} batch sizes valid`);
  }

  const report = {
    benchmark: 'Milestone 2 full-network ONNX Runtime inference (Node)',
    smoke,
    stamp: new Date().toISOString(),
    host: hostInfo(),
    power: { start: startPower, end: powerState() },
    model,
    git,
    scripts,
    ortVersion: rows.find((r) => r.ortVersion)?.ortVersion ?? null,
    method: {
      timer: 'performance.now() around `await session.run(feeds)`, one call in flight; outputs are returned on the CPU, so each sample includes GPU completion and readback',
      excludedFromSteadyState: ['model file read', 'input encoding', 'session creation', 'tensor construction', 'the first run at each batch size'],
      schedule,
      batchSizes: mode.batchSizes,
      gcBetweenWarmupAndMeasurement: true,
      quantiles: 'linear interpolation between order statistics',
      batchOrder: 'ascending, one process per configuration, configurations run sequentially',
      positions: positionSpecs,
      batchContents: 'row i of a batch is position i mod 8',
      correctness: 'first and last run at every batch size compared with the CPU batch-1 reference, every value, under the tolerance',
      tolerance: TOLERANCE,
      minDominantAdapterShare: MIN_DOMINANT_SHARE,
    },
    disclosures: [
      `Both GPU providers keep two shape nodes on CPUExecutionProvider (ONNX Runtime's own choice): ${KNOWN_CPU_SHAPE_NODES.join(', ')}. GPU timings include them; no configuration is fully GPU-resident`,
      'Strict no-CPU-fallback mode (session.disable_cpu_ep_fallback=1) refuses both GPU providers because of these two nodes (Phase 0 probe)',
      'Node WebGPU adapter selection is automatic (high-performance); it is not selectable through onnxruntime-node, so there is no Node WebGPU Intel configuration',
      'These are onnxruntime-node providers, not the browser app (onnxruntime-web wasm with at most 4 threads, and browser WebGPU)',
      `The model is the validated local candidate ${PINNED_SHA256}, not the models.json entry`,
    ],
    referenceGate: Object.keys(gates)[0],
    rows,
  };

  console.log(`\n${formatTable(rows)}`);
  console.log(`\nDisclosure: ${report.disclosures[0]}`);
  if (outPath) {
    writeFileSync(outPath, JSON.stringify(report, null, 1), { flag: 'wx' });
    console.log(`\nWrote ${outPath}`);
  }
  const allValid = rows.every((r) => !r.skipped && !r.failure && r.batches.length === mode.batchSizes.length && r.batches.every((b) => b.valid));
  if (!allValid) process.exitCode = 2;
}

if (process.argv[2] === '--gate') {
  const { config, positionSpecs } = await readStdinJson();
  writeResult(await runGateChild(config, positionSpecs));
} else if (process.argv[2] === '--time') {
  writeResult(await runTimingChild(await readStdinJson()));
} else {
  try {
    await main();
  } catch (error) {
    console.error(`bench-inference: ${error instanceof Error ? error.message : error}`);
    process.exitCode = 1;
  }
}
