// Phase 0 inference probe: which ONNX Runtime Node execution providers run the lc0 model, on which device, and with what CPU fallback
// This is a correctness and backend-identification probe; it times nothing and must not be read as a benchmark
//
// Usage: npm run probe:inference                     (builds dist/, then probes; prints a summary)
//        npm run probe:inference -- --out <file>     (also writes the full JSON report; refuses to overwrite)
//
// Each configuration runs in its own child process, so a crashing provider cannot take down the others and its native
// verbose log can be captured whole. Per configuration the child (runGateChild in inference-support.mjs):
//   1. creates a session with ONNX Runtime's verbose logging, which prints the discovered hardware and the node placements
//   2. runs one batch-1 inference for each probe position, on input planes encoded by the project's own encoder
//   3. while the session is still alive, reads the Windows GPU performance counters for its own PID, so the adapter that
//      did the work is identified by measurement (per-LUID engine running time and memory), not by a provider's claim
// A second child per GPU configuration retries session creation with session.disable_cpu_ep_fallback = 1
// The parent compares every output with the CPU provider's

import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  MANIFEST_SHA256,
  TOLERANCE,
  compareOutputs,
  describePlacement,
  gitRevision,
  identifyAdapter,
  parseLog,
  parseOutArg,
  runGateChild,
  spawnNodeChild,
  verifyModel,
  writeResult,
} from './inference-support.mjs';

const CHILD_TIMEOUT_MS = 180_000;
const MAX_DML_DEVICE_ID = 3;

// Positions from test/fixtures/lc0-reference.ts, chosen for mirroring, history and a full middlegame
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const POSITIONS = Object.freeze([
  { name: 'start position', startFen: START, moves: [] },
  { name: 'Ruy Lopez (full 8-position history)', startFen: START, moves: 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6'.split(' ') },
  { name: 'middlegame', startFen: 'r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8', moves: [] },
]);

const spawnChild = (config) => spawnNodeChild(fileURLToPath(import.meta.url), ['--child', JSON.stringify(config)], { timeoutMs: CHILD_TIMEOUT_MS });

const rowsOf = (result) => result.positions.map((p) => ({ policy: p.policy.data, wdl: p.wdl.data, mlh: p.mlh.data, legal: p.legal }));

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
  const outPath = parseOutArg(process.argv);
  const model = verifyModel();
  console.log(`Model ${model.path}\n  sha256 ${model.sha256} (pinned candidate; manifest expects ${MANIFEST_SHA256.slice(0, 12)}…), ${model.bytes} bytes`);

  const runs = [];
  const run = async (label, config) => {
    process.stdout.write(`Probing ${label} … `);
    const outcome = await spawnChild(config);
    const parsed = parseLog(outcome.log);
    runs.push({ label, config, ...outcome, parsed, log: undefined });
    console.log(outcome.result?.steps?.session?.ok ? 'session ok' : `session failed (exit ${outcome.exitCode}${outcome.signal ? `, ${outcome.signal}` : ''})`);
    return runs.at(-1);
  };

  const cpu = await run('cpu', { provider: { name: 'cpu' } });
  const dml = [];
  for (let id = 0; id <= MAX_DML_DEVICE_ID; id++) {
    const r = await run(`dml deviceId ${id}`, { provider: { name: 'dml', deviceId: id } });
    dml.push(r);
    if (!r.result?.steps?.session?.ok) break; // assumes dense device ids: the first invalid id ends the enumeration
  }
  const webgpu = await run('webgpu', { provider: { name: 'webgpu' } });

  const strict = {};
  for (const r of [...dml.filter((x) => x.result?.steps?.session?.ok), webgpu]) {
    const s = await spawnChild({ ...r.config, strict: true });
    strict[r.label] = { sessionOk: Boolean(s.result?.steps?.session?.ok), error: s.result?.steps?.session?.error ?? null, exitCode: s.exitCode };
  }

  const reference = cpu.result;
  const rows = runs.map((r) => {
    const steps = r.result?.steps;
    const inference = steps?.inference?.ok ?? false;
    return {
      label: r.label,
      exitCode: r.exitCode,
      session: steps?.session ?? null,
      inference: steps?.inference ?? null,
      io: r.result?.io ?? null,
      finiteAndShaped: finiteAndShaped(r.result),
      planesSha256: r.result?.positions?.map((p) => p.planesSha256) ?? null,
      placement: { ...describePlacement(r.config.provider.name, r.parsed.placements), forcedCpuFallbackLogged: r.parsed.forcedCpuFallback },
      strictNoCpuFallback: strict[r.label] ?? null,
      adapter: r.config.provider.name === 'cpu' ? { status: 'cpu' } : identifyAdapter(r.result?.gpuCounters, r.parsed.devices),
      webgpu: r.config.provider.name === 'webgpu' ? r.parsed.webgpu : undefined,
      warnings: r.parsed.warnings,
      comparisonToCpu: r === cpu || !inference || !reference?.positions ? null : compareOutputs(rowsOf(reference), rowsOf(r.result)),
    };
  });

  const report = {
    probe: 'Phase 0 inference provider probe (no timing)',
    stamp: new Date().toISOString(),
    host: { node: process.version, platform: `${process.platform}-${process.arch}` },
    ortSupportedBackends: cpu.result?.supportedBackends ?? null,
    model,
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
      console.log(`    vs CPU: ${fmt('policy')}; ${fmt('wdl')}; ${fmt('mlh')}; best move agrees ${cmp.bestMoveAgreement.agree}/${cmp.bestMoveAgreement.rows}; ${cmp.pass ? 'PASS' : 'FAIL'}`);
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
  writeResult(await runGateChild(JSON.parse(process.argv[3]), POSITIONS));
} else {
  try {
    await main();
  } catch (error) {
    console.error(`probe-inference: ${error instanceof Error ? error.message : error}`);
    process.exitCode = 1;
  }
}
