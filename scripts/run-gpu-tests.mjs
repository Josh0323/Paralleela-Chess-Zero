// Runs vitest.gpu.config.ts once per hardware adapter that dawn.node lists, each in its own process
//
// Usage: npm run test:gpu
//        PCZ_GPU_EXPECT="NAME,NAME" npm run test:gpu   (also reports named adapters that are missing as UNAVAILABLE)
//        PCZ_GPU_ONLY="NAME,NAME" npm run test:gpu     (attempts only these adapters)
//
// Listing never requests an adapter, and software adapters are never requested: requesting WARP crashes dawn.node 0.6.2
// An adapter PASSES only when every test passed and none was skipped; the run fails unless one passed and none failed

import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const SOFTWARE = /microsoft basic render|swiftshader|llvmpipe/i;
// Identical to HARDWARE_BACKENDS in test/gpu/harness.ts
const HARDWARE_BACKENDS = ['d3d12', 'vulkan', 'metal'];
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const reportDir = join(root, 'node_modules', '.cache', 'pcz-gpu', stamp);
mkdirSync(reportDir, { recursive: true });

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
  let message = '';
  try {
    message = JSON.parse(line).message;
  } catch {
    return { adapters: [], error: `adapter listing failed (exit ${result.status}): ${(result.stderr ?? '').slice(0, 300)}` };
  }
  const adapters = [...message.matchAll(/backend: '([^']+)', name: '([^']+)'/g)].map((m) => ({ backend: m[1], name: m[2] }));
  return { adapters, error: adapters.length === 0 ? `no adapters listed: ${message.slice(0, 300)}` : null };
}

function runAdapter(name, backend) {
  const slug = name.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const jsonFile = join(reportDir, `${slug}.vitest.json`);
  console.log(`\n=== ${name} ===`);
  const vitest = join(root, 'node_modules', 'vitest', 'vitest.mjs');
  const result = spawnSync(
    process.execPath,
    [vitest, 'run', '--config', 'vitest.gpu.config.ts', '--reporter=default', '--reporter=json', `--outputFile.json=${jsonFile}`],
    { cwd: root, stdio: 'inherit', env: { ...process.env, PCZ_GPU_ADAPTER: name, PCZ_GPU_BACKEND: backend } },
  );
  const record = { name, exitCode: result.status, signal: result.signal ?? null };
  if (!existsSync(jsonFile)) return { ...record, status: 'CRASHED', detail: 'no Vitest JSON report was written' };
  const json = JSON.parse(readFileSync(jsonFile, 'utf8'));
  const tests = json.testResults.flatMap((file) => file.assertionResults.map((t) => ({ file: file.name, title: t.fullName, status: t.status })));
  const count = (status) => tests.filter((t) => t.status === status).length;
  const counts = {
    files: json.testResults.length,
    total: tests.length,
    passed: count('passed'),
    failed: count('failed'),
    skipped: count('skipped') + count('pending'),
    todo: count('todo'),
  };
  const failedFiles = json.testResults.filter((f) => f.status === 'failed').map((f) => ({ file: f.name, message: (f.message ?? '').slice(0, 300) }));
  let status = 'PASSED';
  if (counts.failed > 0) status = 'FAILED';
  else if (result.status !== 0 || failedFiles.length > 0 || counts.total === 0) status = 'CRASHED';
  else if (counts.skipped > 0 || counts.todo > 0 || counts.passed !== counts.total) status = 'FAILED';
  return { ...record, status, counts, failedFiles, failedTests: tests.filter((t) => t.status === 'failed').map((t) => t.title).slice(0, 20) };
}

const listing = listAdapters();
const names = (v) => (v ?? '').split(',').map((s) => s.trim()).filter(Boolean);
const only = names(process.env.PCZ_GPU_ONLY);
const expected = [...new Set([...names(process.env.PCZ_GPU_EXPECT), ...only])];
const runs = [];
for (const adapter of listing.adapters) {
  if (only.length > 0 && !only.includes(adapter.name)) continue;
  if (SOFTWARE.test(adapter.name)) {
    runs.push({ name: adapter.name, backend: adapter.backend, status: 'REJECTED_SOFTWARE', detail: 'software renderer; never requested' });
    continue;
  }
  if (!HARDWARE_BACKENDS.includes(adapter.backend)) {
    runs.push({ name: adapter.name, backend: adapter.backend, status: 'REJECTED_BACKEND', detail: `backend not in ${HARDWARE_BACKENDS.join(', ')}; never requested` });
    continue;
  }
  const run = runAdapter(adapter.name, adapter.backend);
  runs.push({ ...run, backend: adapter.backend });
}
for (const name of expected) {
  if (!listing.adapters.some((a) => a.name === name)) runs.push({ name, status: 'UNAVAILABLE', detail: 'expected but not listed by dawn.node; untested' });
}

const passed = runs.filter((r) => r.status === 'PASSED');
const broken = runs.filter((r) => r.status === 'FAILED' || r.status === 'CRASHED');
const ok = passed.length > 0 && broken.length === 0;
const report = { stamp, node: process.version, listingError: listing.error, adapters: runs, verdict: ok ? 'PASS' : 'FAIL' };
writeFileSync(join(reportDir, 'report.json'), JSON.stringify(report, null, 2));

console.log('\n=== GPU correctness report ===');
if (listing.error) console.log(`Adapter listing: ${listing.error}`);
for (const r of runs) {
  const c = r.counts ? `${r.counts.passed}/${r.counts.total} passed, ${r.counts.failed} failed, ${r.counts.skipped} skipped, ${r.counts.todo} todo` : r.detail;
  console.log(`${r.status.padEnd(18)} ${r.name} [${r.backend ?? '-'}]: ${c}`);
}
console.log(`Verdict: ${report.verdict}${passed.length === 0 ? ' (no hardware adapter passed)' : ''}`);
console.log(`Report: ${join(reportDir, 'report.json')}`);
process.exit(ok ? 0 : 1);
