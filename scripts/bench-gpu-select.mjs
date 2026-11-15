// Per-adapter runner for the P5 selection microbenchmark (docs/MILESTONE2_GPU_SELECTION_SPEC.md §10, §15)
//
// Usage: npm run bench:gpu-select                       (every hardware adapter dawn.node lists)
//        PCZ_GPU_ONLY="NAME,NAME" npm run bench:gpu-select   (only these adapters)
//        npm run bench:gpu-select -- --out <file.json>  (also copies the combined report to <file.json>; never overwrites, and a missing
//                                                       or empty value exits 2 before any work)
//        PCZ_BENCH_SMOKE=1 npm run bench:gpu-select     (every code path with tiny repetition counts; not a benchmark, --out refused)
//
// Lists adapters in a child process without requesting one (requesting WARP crashes dawn.node 0.6.2), rejects software adapters by name,
// then runs vitest.gpu-bench.config.ts once per hardware adapter in its own process. Adapters run one after another, never concurrently.
// The benchmark fails, rather than reports numbers, if any timed GPU result is a FAIL under the P4 rule, the two GPU paths disagree,
// or the lean CPU baseline's pick differs from Stage 1's.
//
// Power state is read before and after each adapter's run, outside its process and outside all timing. A run is AC-verified only when
// Windows reports the AC line Online at both readings; a reading that is unavailable or unrecognised is "unknown", never assumed to be AC.
//
// Git provenance (HEAD, dirty state, and a fingerprint of the working-tree changes; scripts/bench-support.mjs) is recorded at the start
// and at the end, outside all timing, so a report can be tied to the code it measured.

import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, release, totalmem } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { copyNoOverwrite, gitProvenance, parseOutArg } from './bench-support.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const SOFTWARE = /microsoft basic render|swiftshader|llvmpipe/i;
const smoke = process.env.PCZ_BENCH_SMOKE === '1';
const out = parseOutArg(process.argv.slice(2));
if (out.error) {
  console.error(out.error);
  process.exit(2);
}
const copyTo = out.path;
if (copyTo !== null && smoke) {
  console.error('--out is refused with PCZ_BENCH_SMOKE=1: smoke numbers are not benchmark results');
  process.exit(2);
}
if (copyTo !== null && existsSync(copyTo)) {
  console.error(`--out ${copyTo} already exists; the runner never overwrites a saved report. Choose a new file name.`);
  process.exit(2);
}
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const outDir = join(root, 'node_modules', '.cache', 'pcz-gpu-bench', stamp);
mkdirSync(outDir, { recursive: true });
const gitAtStart = gitProvenance(root);

function listAdapters() {
  const script = `
    const { create } = await import('webgpu');
    try {
      const adapter = await create(['adapter=__pcz_list_adapters__']).requestAdapter();
      console.log(JSON.stringify({ message: adapter ? 'UNEXPECTED_ADAPTER' : 'NO_ADAPTER' }));
    } catch (error) {
      console.log(JSON.stringify({ message: String(error?.message ?? error) }));
    }`;
  const result = spawnSync(process.execPath, ['--input-type=module', '-e', script], { cwd: root, encoding: 'utf8' });
  const line = (result.stdout ?? '').trim().split('\n').pop() ?? '';
  try {
    const message = JSON.parse(line).message;
    return [...message.matchAll(/backend: '([^']+)', name: '([^']+)'/g)].map((m) => ({ backend: m[1], name: m[2] }));
  } catch {
    return [];
  }
}

function run(command, args) {
  try {
    const r = spawnSync(command, args, { encoding: 'utf8', timeout: 30_000 });
    return r.status === 0 ? (r.stdout ?? '').trim() : null;
  } catch {
    return null;
  }
}

/**
 * One power reading. acLine comes only from the Windows power API (GetSystemPowerStatus via SystemInformation.PowerStatus):
 * 'Online' → 'AC', 'Offline' → 'battery', anything else or no reading → 'unknown'.
 * Win32_Battery.BatteryStatus, the power scheme and nvidia-smi values are recorded raw and are never used to infer AC.
 */
function powerState() {
  const reading = { at: new Date().toISOString(), acLine: 'unknown', powerStatus: null, win32Battery: null, powerScheme: null, nvidiaSmi: null };
  if (process.platform !== 'win32') return reading;
  const ps = (cmd) => run('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', cmd]);
  const status = ps(
    'Add-Type -AssemblyName System.Windows.Forms; $s = [System.Windows.Forms.SystemInformation]::PowerStatus; ' +
      '[pscustomobject]@{ PowerLineStatus = $s.PowerLineStatus.ToString(); BatteryChargeStatus = $s.BatteryChargeStatus.ToString(); BatteryLifePercent = $s.BatteryLifePercent } | ConvertTo-Json -Compress',
  );
  try {
    reading.powerStatus = status === null ? null : JSON.parse(status);
  } catch {
    reading.powerStatus = null;
  }
  const line = reading.powerStatus?.PowerLineStatus;
  reading.acLine = line === 'Online' ? 'AC' : line === 'Offline' ? 'battery' : 'unknown';
  const battery = ps('Get-CimInstance Win32_Battery | Select-Object -First 1 BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress');
  try {
    reading.win32Battery = battery ? JSON.parse(battery) : null;
  } catch {
    reading.win32Battery = null;
  }
  reading.powerScheme = run('powercfg', ['/getactivescheme']);
  const smi = run('nvidia-smi', ['--query-gpu=name,pstate,power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu', '--format=csv,noheader,nounits']);
  if (smi !== null) {
    const [name, pstate, powerDrawW, powerLimitW, smClockMHz, maxSmClockMHz, temperatureC] = smi.split('\n')[0].split(',').map((s) => s.trim());
    reading.nvidiaSmi = { name, pstate, powerDrawW, powerLimitW, smClockMHz, maxSmClockMHz, temperatureC };
  }
  return reading;
}

function host() {
  return { cpu: cpus()[0]?.model.trim(), logicalCpus: cpus().length, totalMemGiB: +(totalmem() / 2 ** 30).toFixed(1), os: `${process.platform} ${release()}` };
}

const powerLabel = (before, after) => (before.acLine === 'AC' && after.acLine === 'AC' ? 'AC-verified' : before.acLine === 'battery' || after.acLine === 'battery' ? 'battery' : 'unknown');

const only = (process.env.PCZ_GPU_ONLY ?? '').split(',').map((s) => s.trim()).filter(Boolean);
const adapters = listAdapters();
const runs = [];
for (const adapter of adapters) {
  if (only.length > 0 && !only.includes(adapter.name)) continue;
  if (SOFTWARE.test(adapter.name)) {
    runs.push({ name: adapter.name, status: 'REJECTED_SOFTWARE' });
    continue;
  }
  console.log(`\n=== ${adapter.name} ===`);
  const before = powerState();
  console.log(`Power before: ${before.acLine}`);
  const vitest = join(root, 'node_modules', 'vitest', 'vitest.mjs');
  const r = spawnSync(process.execPath, [vitest, 'run', '--config', 'vitest.gpu-bench.config.ts'], {
    cwd: root,
    stdio: 'inherit',
    env: { ...process.env, PCZ_GPU_ADAPTER: adapter.name, PCZ_BENCH_OUT: outDir },
  });
  const after = powerState();
  const power = { label: powerLabel(before, after), before, after };
  console.log(`Power after: ${after.acLine} → ${power.label}`);
  if (power.label !== 'AC-verified') console.warn(`WARNING: ${adapter.name} was not measured on verified AC power (${power.label})`);
  const file = join(outDir, `${adapter.name.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '')}.json`);
  const data = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : null;
  runs.push({ name: adapter.name, backend: adapter.backend, status: r.status === 0 && data?.workloads?.length > 0 ? 'COMPLETED' : 'FAILED', exitCode: r.status, power, data });
}
for (const name of only) if (!adapters.some((a) => a.name === name)) runs.push({ name, status: 'UNAVAILABLE' });

const measured = runs.filter((r) => r.power);
const powerSummary = measured.length > 0 && measured.every((r) => r.power.label === 'AC-verified') ? 'AC-verified' : measured.some((r) => r.power.label === 'battery') ? 'battery' : 'unknown';
const gitAtEnd = gitProvenance(root);
const git = {
  atStart: gitAtStart,
  atEnd: gitAtEnd,
  unchangedDuringRun: gitAtStart.available && gitAtEnd.available && gitAtStart.head === gitAtEnd.head && gitAtStart.fingerprint === gitAtEnd.fingerprint,
};
if (!git.unchangedDuringRun) console.warn('WARNING: Git provenance is unavailable or the working tree changed during the run; see report.git');
const report = { stamp, smoke, power: powerSummary, host: host(), node: process.version, git, adapters: runs };
const reportFile = join(outDir, 'bench-report.json');
writeFileSync(reportFile, JSON.stringify(report, null, 2));
const copy = copyTo === null ? null : copyNoOverwrite(reportFile, copyTo);
if (copy !== null && !copy.copied) console.error(`--out: ${copy.error}. The report is still at ${reportFile}`);

const f = (x, d = 3) => (x === undefined ? '-' : x < 0.01 ? x.toExponential(2) : x.toFixed(d));
console.log(`\n=== P5 selection benchmark (medians, ms)${smoke ? ' — SMOKE RUN, not benchmark results' : ''} ===`);
for (const run of runs) {
  console.log(`\n${run.status.padEnd(18)} ${run.name}${run.power ? ` [power: ${run.power.label}]` : ''}`);
  if (!run.data) continue;
  for (const w of run.data.workloads) {
    console.log(`  ${w.name}: serialize ${f(w.snapshotMs.serialize.median)}, upload ${f(w.snapshotMs.uploadHost.median)} (to idle ${f(w.snapshotMs.uploadUntilQueueIdle.median)})`);
    console.log('    batch  cpu ref  cpu lean   gpu e2e   enc+sub  sub→done    kernel  readback    decode  one-shot  ref/gpu lean/gpu NEAR_TIE FAIL');
    for (const b of w.batches) {
      const p = b.gpuPhasesMs;
      console.log(
        `    ${String(b.size).padStart(5)} ${[b.cpuMs, b.cpuLeanMs, b.gpuEndToEndMs, p.encodeSubmit, p.submitToDone, p.kernelTimestamp, p.readback, p.decode, b.gpuOneShotIncludingUploadMs]
          .map((s) => f(s.median).padStart(9))
          .join(' ')} ${f(b.medianRatios.cpuReferenceOverGpuEndToEnd, 2).padStart(8)} ${f(b.medianRatios.cpuLeanOverGpuEndToEnd, 2).padStart(8)} ${String(b.correctness.counts.NEAR_TIE).padStart(8)} ${String(b.correctness.counts.FAIL).padStart(4)}`,
      );
    }
  }
}
console.log(`\nPower: ${powerSummary}`);
console.log(`Git: ${gitAtStart.available ? `${gitAtStart.head} (${gitAtStart.dirty ? `dirty, ${gitAtStart.changedFiles} changed files, ${gitAtStart.fingerprint}` : 'clean'})` : gitAtStart.error}`);
console.log(`Report: ${reportFile}${copy?.copied ? `\nCopied to: ${copyTo}` : ''}`);
const ok = runs.some((r) => r.status === 'COMPLETED') && !runs.some((r) => r.status === 'FAILED') && (copy === null || copy.copied);
process.exit(ok ? 0 : 1);
