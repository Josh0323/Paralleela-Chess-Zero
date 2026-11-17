// Shared by scripts/probe-inference.mjs and scripts/bench-inference.mjs: model identity, backend configuration, the gate
// child (verbose session, batch-1 outputs, GPU counters), log parsing, adapter identification and output comparison
// Everything here was validated by the Phase 0 probe; the benchmark reuses it rather than re-deriving backend selection

import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const MODEL_PATH = join(ROOT, 'app', 'public', 'models', 't1-256x10.onnx');
// The validated local candidate (test/engine/lc0/reference.test.ts passes on it); it is NOT the models.json entry (ccb65b20…)
export const PINNED_SHA256 = '6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea';
export const MANIFEST_SHA256 = 'ccb65b20eb1419e35b5dac2b83c411bd01fd1ac1a05a6c5e4ec7a44ac4c98752';
export const RESULT_MARKER = 'INFERENCE_RESULT ';

// lc0's cross-backend check (network_check.cc, as cited in the lc0 validation suite): |a − b| ≤ max(rel · max(|a|, |b|), abs)
// Two official lc0 CPU backends (BLAS, Eigen) differ by at most 8.8e-6 on logits, so float32 reorderings stay well inside it
export const TOLERANCE = Object.freeze({ relative: 1e-4, absolute: 1e-5, source: 'lc0 network_check.cc cross-backend criterion' });

// The two shape nodes ONNX Runtime deliberately keeps on the CPU for both GPU providers (Phase 0 probe, a71c725)
export const KNOWN_CPU_SHAPE_NODES = Object.freeze(['Slice (/attn_body/batch)', 'Concat (/attn_body/pos_encoding_shape)']);

export const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
export const planesSha256 = (planes) => sha256(Buffer.from(planes.buffer, planes.byteOffset, planes.byteLength));

export function loadOrt() {
  return createRequire(join(ROOT, 'package.json'))('onnxruntime-node');
}

export async function loadLibrary() {
  const entry = join(ROOT, 'dist', 'index.js');
  if (!existsSync(entry)) throw new Error('dist/index.js is missing; run `npm run build` first (the npm scripts do)');
  return import(pathToFileURL(entry).href);
}

/** Reads the model and refuses anything but the pinned candidate */
export function verifyModel() {
  if (!existsSync(MODEL_PATH)) throw new Error(`Model not found at ${MODEL_PATH}`);
  const bytes = readFileSync(MODEL_PATH);
  const modelSha256 = sha256(bytes);
  if (modelSha256 !== PINNED_SHA256) throw new Error(`Model sha256 ${modelSha256} is not the pinned candidate ${PINNED_SHA256}`);
  // Repo-relative, so reports do not record the local absolute path (which contains the user's home directory)
  return { path: relative(ROOT, MODEL_PATH).split(sep).join('/'), sha256: modelSha256, bytes: bytes.length, manifestSha256: MANIFEST_SHA256, matchesManifest: modelSha256 === MANIFEST_SHA256 };
}

/** Encodes positions with the project's own encoder; each entry also carries its legal moves' policy indices */
export async function encodePositions(positions) {
  const { ChessState, encodeClassical112, positionFens, lc0PolicyIndex } = await loadLibrary();
  return positions.map((p) => {
    const state = ChessState.fromSnapshot({ startFen: p.startFen, moves: p.moves });
    const planes = encodeClassical112(positionFens(state));
    const legal = state.legalMoves().map((move) => ({ id: move.id, index: lc0PolicyIndex(move, state.sideToMove) }));
    return { name: p.name, planes, legal };
  });
}

/**
 * Session options for one configuration
 * config.provider is an ONNX Runtime provider entry, e.g. { name: 'dml', deviceId: 1 }
 * config.intraOpNumThreads, when set, fixes the CPU thread pool (ONNX Runtime's default of 0 picks a size it does not log)
 */
export function sessionOptions(config, { verbose = false, strict = false } = {}) {
  const options = { executionProviders: [config.provider], logSeverityLevel: verbose ? 0 : 2, logVerbosityLevel: 0 };
  // ONNX Runtime's DirectML documentation requires sequential execution and no memory pattern
  if (config.provider.name === 'dml') Object.assign(options, { executionMode: 'sequential', enableMemPattern: false });
  if (config.intraOpNumThreads !== undefined) options.intraOpNumThreads = config.intraOpNumThreads;
  if (strict) options.extra = { session: { disable_cpu_ep_fallback: '1' } };
  return options;
}

/**
 * Gate child: a verbose session plus one batch-1 inference per position, then GPU counters while the session is alive
 * The verbose log (stderr) carries the discovered hardware and the node placements; the parent parses it with parseLog
 */
export async function runGateChild(config, positionSpecs) {
  const out = { config, pid: process.pid, steps: {} };
  try {
    const ort = loadOrt();
    ort.env.logLevel = 'verbose';
    out.ortVersion = ort.env.versions?.node ?? null;
    out.supportedBackends = ort.listSupportedBackends();
    const options = sessionOptions(config, { verbose: true, strict: config.strict === true });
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

    if (config.strict !== true) {
      const positions = await encodePositions(positionSpecs);
      out.positions = [];
      try {
        for (const position of positions) {
          const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', position.planes, [1, 112, 8, 8]) };
          const result = await session.run(feeds);
          const tensor = (name) => ({ dims: [...result[name].dims], type: result[name].type, data: Array.from(result[name].data) });
          out.positions.push({
            name: position.name,
            planesSha256: planesSha256(position.planes),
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

/** Windows GPU performance counters for one process, summed per adapter LUID */
export function readGpuCounters(pid) {
  const script = [
    `$n = 'pid_${pid}_'`,
    "(Get-Counter -Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage','\\GPU Engine(*)\\Running Time' -ErrorAction SilentlyContinue).CounterSamples |",
    '  Where-Object { $_.CookedValue -gt 0 -and $_.Path.Contains($n) } |',
    "  ForEach-Object { $_.Path + '|' + $_.CookedValue }",
  ].join('\n');
  try {
    const text = powershell(script);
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

export function powershell(script, timeout = 60_000) {
  // Progress records ("Preparing modules for first use") would otherwise reach stderr as CLIXML
  const encoded = Buffer.from(`$ProgressPreference = 'SilentlyContinue'\n${script}`, 'utf16le').toString('base64');
  return execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-EncodedCommand', encoded], {
    encoding: 'utf8',
    timeout,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

/**
 * Runs `node <script> <args…>` with optional JSON on stdin and returns the JSON line after RESULT_MARKER on stdout
 * stderr (ONNX Runtime's native log) is returned separately and never parsed as the result
 */
export function spawnNodeChild(script, args, { stdin, timeoutMs, nodeArgs = [] }) {
  return new Promise((resolvePromise) => {
    const child = spawn(process.execPath, [...nodeArgs, script, ...args], { cwd: ROOT, windowsHide: true });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => (stdout += chunk));
    child.stderr.on('data', (chunk) => (stderr += chunk));
    const timer = setTimeout(() => child.kill(), timeoutMs);
    child.on('close', (code, signal) => {
      clearTimeout(timer);
      const line = stdout.split(/\r?\n/).find((l) => l.startsWith(RESULT_MARKER));
      let result = null;
      try {
        result = line ? JSON.parse(line.slice(RESULT_MARKER.length)) : null;
      } catch {
        result = null;
      }
      resolvePromise({ exitCode: code, signal, timedOut: signal !== null && !line, result, log: stdout + '\n' + stderr });
    });
    if (stdin !== undefined) child.stdin.end(JSON.stringify(stdin));
    else child.stdin.end();
  });
}

export function writeResult(result) {
  process.stdout.write('\n' + RESULT_MARKER + JSON.stringify(result) + '\n');
}

export function parseLog(log) {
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

const PROVIDER_EP = Object.freeze({ cpu: 'CPUExecutionProvider', dml: 'DmlExecutionProvider', webgpu: 'WebGpuExecutionProvider' });

/** Node placement for a configuration, from parseLog's placements */
export function describePlacement(providerName, placements) {
  if (providerName === 'cpu') {
    return { status: 'not logged: ONNX Runtime prints no placement list for a CPU-only session, so CPU placement is implied, not observed' };
  }
  if (Object.keys(placements).length === 0) return { status: 'unverified', reason: 'no node placement lines in the verbose log' };
  const cpuNodes = placements.CPUExecutionProvider?.nodes ?? [];
  return {
    status: cpuNodes.length === 0 ? 'all nodes on the requested provider' : 'partial CPU fallback',
    requested: PROVIDER_EP[providerName],
    counts: Object.fromEntries(Object.entries(placements).map(([ep, v]) => [ep, v.count])),
    cpuNodes,
    onlyKnownShapeNodesOnCpu: cpuNodes.every((n) => KNOWN_CPU_SHAPE_NODES.includes(n)),
  };
}

// Engine running time is the evidence that an adapter executed work for this process; memory alone can come from enumeration
export function identifyAdapter(counters, devices) {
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
  if (active.length === 1) return { status: 'identified', adapter: active[0].adapter, dominant: active[0].adapter, dominantShare: 1, evidence: rows };
  if (active.length === 0) return { status: 'no-gpu-work', adapter: null, evidence: rows };
  // Several adapters can show activity (e.g. Dawn initializes every adapter); report the dominant one and its share, not a guess
  const total = active.reduce((sum, r) => sum + r.engineRunningTimeMs, 0);
  const top = active.reduce((a, b) => (b.engineRunningTimeMs > a.engineRunningTimeMs ? b : a));
  return { status: 'multiple', adapter: active.map((r) => r.adapter), dominant: top.adapter, dominantShare: top.engineRunningTimeMs / total, evidence: rows };
}

/**
 * Compares candidate output rows with reference rows under TOLERANCE
 * Each row is { policy, wdl, mlh } (arrays or typed arrays) plus legal [{ id, index }] for the best-legal-move check
 */
export function compareOutputs(referenceRows, candidateRows) {
  const result = {};
  for (const head of ['policy', 'wdl', 'mlh']) {
    let maxAbs = 0;
    let maxRel = 0;
    let violations = 0;
    let count = 0;
    let finite = true;
    for (const [r, row] of candidateRows.entries()) {
      const a = referenceRows[r][head];
      const b = row[head];
      for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(b[i])) finite = false;
        const diff = Math.abs(a[i] - b[i]);
        const scale = Math.max(Math.abs(a[i]), Math.abs(b[i]));
        maxAbs = Math.max(maxAbs, diff);
        if (scale > 0) maxRel = Math.max(maxRel, diff / scale);
        if (!(diff <= Math.max(TOLERANCE.relative * scale, TOLERANCE.absolute))) violations++;
        count++;
      }
    }
    result[head] = { values: count, maxAbs, maxRel, violations, finite };
  }
  // Best legal move by raw logit, per row
  const best = (logits, legal) => legal.reduce((x, y) => (logits[y.index] > logits[x.index] ? y : x)).id;
  const agreements = candidateRows.map((row, r) => best(referenceRows[r].policy, row.legal) === best(row.policy, row.legal));
  result.bestMoveAgreement = { agree: agreements.filter(Boolean).length, rows: agreements.length };
  result.pass = ['policy', 'wdl', 'mlh'].every((h) => result[h].violations === 0 && result[h].finite) && agreements.every(Boolean);
  return result;
}

export function gitRevision() {
  try {
    const git = (...args) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
    const status = git('status', '--porcelain', '--untracked-files=normal');
    return { head: git('rev-parse', 'HEAD'), dirty: status !== '', status: status === '' ? [] : status.split(/\r?\n/) };
  } catch (error) {
    return { error: String(error?.message ?? error) };
  }
}

/** Parses `<flag> <path>` and refuses an existing file before any work starts */
export function parsePathArg(argv, flag) {
  const index = argv.indexOf(flag);
  if (index < 0) return null;
  const value = argv[index + 1];
  if (!value || value.startsWith('--')) throw new Error(`${flag} needs a file path`);
  const path = resolve(value);
  if (existsSync(path)) throw new Error(`Refusing to overwrite ${path}`);
  return path;
}

/** Parses `--out <path>` and refuses an existing file before any work starts */
export function parseOutArg(argv) {
  return parsePathArg(argv, '--out');
}
