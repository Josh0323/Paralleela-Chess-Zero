// Phase 0 inference probe: which ONNX Runtime Node execution providers run the lc0 model, on which device, and with what CPU fallback
// This is a correctness and backend-identification probe; it times nothing and must not be read as a benchmark
//
// Usage: npm run probe:inference                     (builds dist/, then probes; prints a summary)
//        npm run probe:inference -- --out <file>     (also writes the full JSON report; refuses to overwrite)
//
// Each configuration runs in its own child process, so a crashing provider cannot take down the others and its native
// verbose log can be captured whole. Per configuration the child:
//   1. creates a session with ONNX Runtime's verbose logging, which prints the discovered hardware and the node placements
//   2. runs one batch-1 inference for each probe position, on input planes encoded by the project's own encoder
//   3. while the session is still alive, reads the Windows GPU performance counters for its own PID, so the adapter that
//      did the work is identified by measurement (per-LUID engine running time and memory), not by a provider's claim
// A second child per GPU configuration retries session creation with session.disable_cpu_ep_fallback = 1
// The parent compares every output with the CPU provider's

import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_PATH = join(ROOT, 'app', 'public', 'models', 't1-256x10.onnx');
// The validated local candidate (test/engine/lc0/reference.test.ts passes on it); it is NOT the models.json entry (ccb65b20…)
const PINNED_SHA256 = '6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea';
const MANIFEST_SHA256 = 'ccb65b20eb1419e35b5dac2b83c411bd01fd1ac1a05a6c5e4ec7a44ac4c98752';
const CHILD_TIMEOUT_MS = 180_000;
const MAX_DML_DEVICE_ID = 3;

// lc0's cross-backend check (network_check.cc, as cited in the lc0 validation suite): |a − b| ≤ max(rel · max(|a|, |b|), abs)
// Two official lc0 CPU backends (BLAS, Eigen) differ by at most 8.8e-6 on logits, so float32 reorderings stay well inside it
const TOLERANCE = Object.freeze({ relative: 1e-4, absolute: 1e-5, source: 'lc0 network_check.cc cross-backend criterion' });

// Positions from test/fixtures/lc0-reference.ts, chosen for mirroring, history and a full middlegame
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const POSITIONS = Object.freeze([
  { name: 'start position', startFen: START, moves: [] },
  { name: 'Ruy Lopez (full 8-position history)', startFen: START, moves: 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6'.split(' ') },
  { name: 'middlegame', startFen: 'r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8', moves: [] },
]);

// Windows display adapters are named by ONNX Runtime's device discovery (LUID in decimal); counters use the LUID in hex
const RESULT_MARKER = 'PROBE_RESULT ';

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

async function loadLibrary() {
  const entry = join(ROOT, 'dist', 'index.js');
  if (!existsSync(entry)) throw new Error('dist/index.js is missing; run `npm run build` first (npm run probe:inference does)');
  return import(pathToFileURL(entry).href);
}

async function encodePositions() {
  const { ChessState, encodeClassical112, positionFens, lc0PolicyIndex } = await loadLibrary();
  return POSITIONS.map((p) => {
    const state = ChessState.fromSnapshot({ startFen: p.startFen, moves: p.moves });
    const planes = encodeClassical112(positionFens(state));
    const legal = state.legalMoves().map((move) => ({ id: move.id, index: lc0PolicyIndex(move, state.sideToMove) }));
    return { name: p.name, planes, legal };
  });
}

// ---------------------------------------------------------------- child

async function runChild(config) {
  const out = { config, pid: process.pid, steps: {} };
  try {
    const { createRequire } = await import('node:module');
    const ort = createRequire(join(ROOT, 'package.json'))('onnxruntime-node');
    ort.env.logLevel = 'verbose';
    out.ortVersion = ort.env.versions?.node ?? null;
    out.supportedBackends = ort.listSupportedBackends();

    const options = { executionProviders: [config.provider], logSeverityLevel: 0, logVerbosityLevel: 0 };
    // ONNX Runtime's DirectML documentation requires sequential execution and no memory pattern
    if (config.provider.name === 'dml') Object.assign(options, { executionMode: 'sequential', enableMemPattern: false });
    if (config.strict) options.extra = { session: { disable_cpu_ep_fallback: '1' } };
    out.sessionOptions = options;

    let session;
    try {
      session = await ort.InferenceSession.create(MODEL_PATH, options);
      out.steps.session = { ok: true };
    } catch (error) {
      out.steps.session = { ok: false, error: String(error?.message ?? error) };
      return out;
    }
    out.io = {
      inputs: session.inputMetadata.map((m) => ({ name: m.name, type: m.type, shape: m.shape })),
      outputs: session.outputMetadata.map((m) => ({ name: m.name, type: m.type, shape: m.shape })),
    };

    if (!config.strict) {
      const positions = await encodePositions();
      out.positions = [];
      try {
        for (const position of positions) {
          const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', position.planes, [1, 112, 8, 8]) };
          const result = await session.run(feeds);
          const tensor = (name) => ({ dims: [...result[name].dims], type: result[name].type, data: Array.from(result[name].data) });
          out.positions.push({
            name: position.name,
            planesSha256: sha256(Buffer.from(position.planes.buffer, position.planes.byteOffset, position.planes.byteLength)),
            legal: position.legal,
            policy: tensor('/output/policy'),
            wdl: tensor('/output/wdl'),
            mlh: tensor('/output/mlh'),
          });
        }
        out.steps.inference = { ok: true };
      } catch (error) {
        out.steps.inference = { ok: false, error: String(error?.message ?? error) };
      }
      // Read while the session (and its device) is still alive
      out.gpuCounters = readGpuCounters(process.pid);
    }
    await session.release();
  } catch (error) {
    out.steps.fatal = { ok: false, error: String(error?.stack ?? error) };
  }
  return out;
}

function readGpuCounters(pid) {
  const script = [
    `$n = 'pid_${pid}_'`,
    "(Get-Counter -Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage','\\GPU Engine(*)\\Running Time' -ErrorAction SilentlyContinue).CounterSamples |",
    '  Where-Object { $_.CookedValue -gt 0 -and $_.Path.Contains($n) } |',
    "  ForEach-Object { $_.Path + '|' + $_.CookedValue }",
  ].join('\n');
  try {
    const text = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(script, 'utf16le').toString('base64')], {
      encoding: 'utf8',
      timeout: 60_000,
    });
    const perLuid = {};
    for (const line of text.split(/\r?\n/)) {
      const [path, value] = line.split('|');
      const luid = /luid_0x[0-9a-f]+_(0x[0-9a-f]+)/i.exec(path ?? '')?.[1];
      if (!luid || value === undefined) continue;
      const key = /dedicated usage/i.test(path) ? 'dedicatedBytes' : /shared usage/i.test(path) ? 'sharedBytes' : 'engineRunningTime100ns';
      const entry = (perLuid[luid.toLowerCase()] ??= { dedicatedBytes: 0, sharedBytes: 0, engineRunningTime100ns: 0 });
      entry[key] += Number(value);
    }
    return { ok: true, perLuid };
  } catch (error) {
    return { ok: false, error: String(error?.message ?? error) };
  }
}

// ---------------------------------------------------------------- parent

function spawnChild(config) {
  return new Promise((resolvePromise) => {
    const child = spawn(process.execPath, [fileURLToPath(import.meta.url), '--child', JSON.stringify(config)], { cwd: ROOT, windowsHide: true });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => (stdout += chunk));
    child.stderr.on('data', (chunk) => (stderr += chunk));
    const timer = setTimeout(() => child.kill(), CHILD_TIMEOUT_MS);
    child.on('close', (code, signal) => {
      clearTimeout(timer);
      const line = stdout.split(/\r?\n/).find((l) => l.startsWith(RESULT_MARKER));
      let result = null;
      try {
        result = line ? JSON.parse(line.slice(RESULT_MARKER.length)) : null;
      } catch {
        result = null;
      }
      resolvePromise({ config, exitCode: code, signal, result, log: stdout + '\n' + stderr });
    });
  });
}

function parseLog(log) {
  const lines = log.split(/\r?\n/);
  const devices = [];
  for (const line of lines) {
    const m = /Discovered OrtHardwareDevice \{vendor_id:(\w+), device_id:(\w+), vendor:([^,]*), type:(\d+), metadata: \[(.*)\]\}/.exec(line);
    if (!m) continue;
    const meta = Object.fromEntries([...m[5].matchAll(/(\w+)=([^,]*),/g)].map((x) => [x[1], x[2].trim()]));
    devices.push({ vendorId: m[1], deviceId: m[2], vendor: m[3], type: ['cpu', 'gpu', 'npu'][Number(m[4])] ?? m[4], ...meta });
  }
  // VerifyEachNodeIsAssignedToAnEp prints "Node(s) placed on [EP]. Number of nodes: N" followed by one "  OpType (name)" line per node
  const placements = {};
  let current = null;
  for (const line of lines) {
    const header = /Node\(s\) placed on \[(\w+)\]\. Number of nodes: (\d+)/.exec(line);
    if (header) {
      current = header[1];
      placements[current] = { count: Number(header[2]), nodes: [] };
      continue;
    }
    const node = current && /VerifyEachNodeIsAssignedToAnEp\]\s{3,}(\S+) \((.*)\)\s*$/.exec(line);
    if (node) placements[current].nodes.push(`${node[1]} (${node[2]})`);
    else if (current && !/VerifyEachNodeIsAssignedToAnEp/.test(line)) current = null;
  }
  const grab = (re) => lines.map((l) => re.exec(l)?.[1]).filter((x) => x !== undefined);
  return {
    devices,
    placements,
    forcedCpuFallback: grab(/Force fallback to CPU execution for node: (\S+)/),
    webgpu: {
      adapterIndex: grab(/WebGPU EP adapter index: (.*)$/)[0] ?? null,
      powerPreference: grab(/WebGPU EP power preference: (.*)$/)[0] ?? null,
      dawnBackendType: grab(/WebGPU EP Dawn backend type: (.*)$/)[0] ?? null,
    },
    // eslint-disable-next-line no-control-regex
    warnings: lines.filter((l) => /\[(W|E):onnxruntime/.test(l)).map((l) => l.replace(/^.*?\] /, '').replace(/\u001b\[[0-9;]*m/g, '')).slice(0, 20),
  };
}

// Engine running time is the evidence that an adapter executed work for this process; memory alone can come from enumeration
function identifyAdapter(counters, devices) {
  if (!counters?.ok) return { status: 'unverified', reason: `GPU counters unavailable: ${counters?.error ?? 'not read'}` };
  const byLuid = Object.fromEntries(
    devices.filter((d) => d.LUID).map((d) => ['0x' + Number(d.LUID).toString(16).padStart(8, '0'), d.Description]),
  );
  const rows = Object.entries(counters.perLuid).map(([luid, c]) => ({
    luid,
    adapter: byLuid[luid] ?? `unknown LUID ${luid}`,
    engineRunningTimeMs: c.engineRunningTime100ns / 1e4,
    dedicatedMiB: c.dedicatedBytes / 2 ** 20,
    sharedMiB: c.sharedBytes / 2 ** 20,
  }));
  const active = rows.filter((r) => r.engineRunningTimeMs > 0);
  if (active.length === 1) return { status: 'identified', adapter: active[0].adapter, evidence: rows };
  if (active.length === 0) return { status: 'no-gpu-work', adapter: null, evidence: rows };
  // Several adapters can show activity (e.g. Dawn initializes every adapter); report the dominant one and its share, not a guess
  const total = active.reduce((sum, r) => sum + r.engineRunningTimeMs, 0);
  const top = active.reduce((a, b) => (b.engineRunningTimeMs > a.engineRunningTimeMs ? b : a));
  return { status: 'multiple', adapter: active.map((r) => r.adapter), dominant: top.adapter, dominantShare: top.engineRunningTimeMs / total, evidence: rows };
}

function compare(reference, candidate) {
  const result = {};
  for (const head of ['policy', 'wdl', 'mlh']) {
    let maxAbs = 0;
    let maxRel = 0;
    let violations = 0;
    let count = 0;
    let finite = true;
    for (const [p, position] of candidate.positions.entries()) {
      const a = reference.positions[p][head].data;
      const b = position[head].data;
      for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(b[i])) finite = false;
        const diff = Math.abs(a[i] - b[i]);
        const scale = Math.max(Math.abs(a[i]), Math.abs(b[i]));
        maxAbs = Math.max(maxAbs, diff);
        if (scale > 0) maxRel = Math.max(maxRel, diff / scale);
        if (diff > Math.max(TOLERANCE.relative * scale, TOLERANCE.absolute)) violations++;
        count++;
      }
    }
    result[head] = { values: count, maxAbs, maxRel, violations, finite };
  }
  // Best legal move by raw logit, per position
  result.bestMoveAgreement = candidate.positions.map((position, p) => {
    const best = (logits) => position.legal.reduce((x, y) => (logits[y.index] > logits[x.index] ? y : x)).id;
    return best(reference.positions[p].policy.data) === best(position.policy.data);
  });
  result.pass = ['policy', 'wdl', 'mlh'].every((h) => result[h].violations === 0 && result[h].finite) && result.bestMoveAgreement.every(Boolean);
  return result;
}

function gitRevision() {
  try {
    const git = (...args) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
    return { head: git('rev-parse', 'HEAD'), dirty: git('status', '--porcelain', '--untracked-files=normal') !== '' };
  } catch (error) {
    return { error: String(error?.message ?? error) };
  }
}

function finiteAndShaped(result) {
  if (!result?.positions?.length) return false;
  return result.positions.every(
    (p) =>
      p.policy.dims.join() === '1,1858' &&
      p.wdl.dims.join() === '1,3' &&
      p.mlh.dims.join() === '1,1' &&
      [...p.policy.data, ...p.wdl.data, ...p.mlh.data].every(Number.isFinite),
  );
}

async function main() {
  const outIndex = process.argv.indexOf('--out');
  const outPath = outIndex > 0 ? resolve(process.argv[outIndex + 1] ?? '') : null;
  if (outPath && existsSync(outPath)) throw new Error(`Refusing to overwrite ${outPath}`);

  if (!existsSync(MODEL_PATH)) throw new Error(`Model not found at ${MODEL_PATH}`);
  const bytes = readFileSync(MODEL_PATH);
  const modelSha256 = sha256(bytes);
  if (modelSha256 !== PINNED_SHA256) throw new Error(`Model sha256 ${modelSha256} is not the pinned candidate ${PINNED_SHA256}`);
  console.log(`Model ${MODEL_PATH}\n  sha256 ${modelSha256} (pinned candidate; manifest expects ${MANIFEST_SHA256.slice(0, 12)}…), ${bytes.length} bytes`);

  const runs = [];
  const run = async (label, config) => {
    process.stdout.write(`Probing ${label} … `);
    const outcome = await spawnChild(config);
    const parsed = parseLog(outcome.log);
    runs.push({ label, ...outcome, parsed, log: undefined });
    console.log(outcome.result?.steps?.session?.ok ? 'session ok' : `session failed (exit ${outcome.exitCode}${outcome.signal ? `, ${outcome.signal}` : ''})`);
    return runs.at(-1);
  };

  const cpu = await run('cpu', { provider: { name: 'cpu' } });
  const dml = [];
  for (let id = 0; id <= MAX_DML_DEVICE_ID; id++) {
    const r = await run(`dml deviceId ${id}`, { provider: { name: 'dml', deviceId: id } });
    dml.push(r);
    if (!r.result?.steps?.session?.ok) break; // device ids are dense; the first invalid id ends the enumeration
  }
  const webgpu = await run('webgpu', { provider: { name: 'webgpu' } });

  const strict = {};
  for (const r of [...dml.filter((x) => x.result?.steps?.session?.ok), webgpu]) {
    const s = await spawnChild({ ...r.config, strict: true });
    strict[r.label] = { sessionOk: Boolean(s.result?.steps?.session?.ok), error: s.result?.steps?.session?.error ?? null, exitCode: s.exitCode };
  }

  const reference = cpu.result;
  const rows = runs.map((r) => {
    const ok = r.result?.steps;
    const inference = ok?.inference?.ok ?? false;
    const requested = { cpu: 'CPUExecutionProvider', dml: 'DmlExecutionProvider', webgpu: 'WebGpuExecutionProvider' }[r.config.provider.name];
    const onCpu = r.config.provider.name === 'cpu' ? [] : r.parsed.placements.CPUExecutionProvider?.nodes ?? [];
    return {
      label: r.label,
      exitCode: r.exitCode,
      session: ok?.session ?? null,
      inference: ok?.inference ?? null,
      io: r.result?.io ?? null,
      finiteAndShaped: finiteAndShaped(r.result),
      planesSha256: r.result?.positions?.map((p) => p.planesSha256) ?? null,
      placement:
        r.config.provider.name === 'cpu'
          ? { status: 'not logged: ONNX Runtime prints no placement list for a CPU-only session, so CPU placement is implied, not observed' }
          : Object.keys(r.parsed.placements).length === 0
            ? { status: 'unverified', reason: 'no node placement lines in the verbose log' }
            : {
                status: onCpu.length === 0 ? 'all nodes on the requested provider' : 'partial CPU fallback',
                requested,
                counts: Object.fromEntries(Object.entries(r.parsed.placements).map(([ep, v]) => [ep, v.count])),
                cpuNodes: onCpu,
                forcedCpuFallbackLogged: r.parsed.forcedCpuFallback,
              },
      strictNoCpuFallback: strict[r.label] ?? null,
      adapter: r.config.provider.name === 'cpu' ? { status: 'cpu' } : identifyAdapter(r.result?.gpuCounters, r.parsed.devices),
      webgpu: r.config.provider.name === 'webgpu' ? r.parsed.webgpu : undefined,
      warnings: r.parsed.warnings,
      comparisonToCpu: r === cpu || !inference || !reference?.positions ? null : compare(reference, r.result),
    };
  });

  const report = {
    probe: 'Phase 0 inference provider probe (no timing)',
    stamp: new Date().toISOString(),
    host: { node: process.version, platform: `${process.platform}-${process.arch}` },
    ortSupportedBackends: cpu.result?.supportedBackends ?? null,
    model: { path: MODEL_PATH, sha256: modelSha256, bytes: bytes.length, manifestSha256: MANIFEST_SHA256, matchesManifest: modelSha256 === MANIFEST_SHA256 },
    positions: POSITIONS.map((p) => p.name),
    tolerance: TOLERANCE,
    discoveredDevices: cpu.parsed.devices,
    git: gitRevision(),
    limitations: [
      'No timing: this probe identifies backends and checks numerics only',
      'GPU placement comes from ONNX Runtime verbose logs; nodes on CPUExecutionProvider are listed per row, and strict no-fallback mode is reported separately',
      'Adapter identity comes from Windows GPU performance counters for the child PID, matched to ONNX Runtime device-discovery LUIDs',
      'Outputs are compared with this run of the CPU provider at batch 1, not with lc0 itself',
    ],
    rows,
  };

  console.log('\nDiscovered hardware (ONNX Runtime device discovery)');
  for (const d of report.discoveredDevices) console.log(`  ${d.type}: ${d.Description ?? d.vendor}${d.DxgiAdapterNumber !== undefined ? `, DXGI adapter ${d.DxgiAdapterNumber}, LUID ${d.LUID}` : ''}`);
  console.log('\nResults');
  for (const r of rows) {
    const cmp = r.comparisonToCpu;
    const adapter =
      r.adapter.status === 'identified'
        ? r.adapter.adapter
        : r.adapter.status === 'multiple'
          ? `multiple (dominant ${r.adapter.dominant}, ${(100 * r.adapter.dominantShare).toFixed(1)}% of GPU engine time; also ${r.adapter.adapter.filter((a) => a !== r.adapter.dominant).join(', ')})`
          : r.adapter.status;
    const placement = r.placement.counts ? Object.entries(r.placement.counts).map(([k, v]) => `${k}=${v}`).join(' ') : r.placement.status;
    console.log(`  ${r.label}: session=${r.session?.ok ?? false} inference=${r.inference?.ok ?? false} finite/shaped=${r.finiteAndShaped} adapter=${adapter}`);
    console.log(`    placement: ${placement}${r.placement.cpuNodes?.length ? ` | CPU nodes: ${r.placement.cpuNodes.join(', ')}` : ''}`);
    if (r.strictNoCpuFallback) console.log(`    strict (disable_cpu_ep_fallback=1): session=${r.strictNoCpuFallback.sessionOk}${r.strictNoCpuFallback.error ? ` (${r.strictNoCpuFallback.error.slice(0, 140)})` : ''}`);
    if (r.webgpu) console.log(`    webgpu: adapter index ${r.webgpu.adapterIndex}, power preference ${r.webgpu.powerPreference}, Dawn backend type ${r.webgpu.dawnBackendType}`);
    if (cmp) {
      const fmt = (h) => `${h} maxAbs ${cmp[h].maxAbs.toExponential(2)} maxRel ${cmp[h].maxRel.toExponential(2)} violations ${cmp[h].violations}/${cmp[h].values}`;
      console.log(`    vs CPU: ${fmt('policy')}; ${fmt('wdl')}; ${fmt('mlh')}; best move agrees ${cmp.bestMoveAgreement.join('/')}; ${cmp.pass ? 'PASS' : 'FAIL'}`);
    }
    if (!r.session?.ok && r.session?.error) console.log(`    error: ${r.session.error.slice(0, 300)}`);
    if (r.inference && !r.inference.ok) console.log(`    inference error: ${r.inference.error.slice(0, 300)}`);
  }

  if (outPath) {
    writeFileSync(outPath, JSON.stringify(report, null, 1), { flag: 'wx' });
    console.log(`\nWrote ${outPath}`);
  }
}

if (process.argv[2] === '--child') {
  const config = JSON.parse(process.argv[3]);
  const result = await runChild(config);
  process.stdout.write('\n' + RESULT_MARKER + JSON.stringify(result) + '\n');
} else {
  try {
    await main();
  } catch (error) {
    console.error(`probe-inference: ${error instanceof Error ? error.message : error}`);
    process.exitCode = 1;
  }
}
