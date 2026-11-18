// Per-adapter runner for the real-WebGPU correctness suite (docs/MILESTONE2_GPU_SELECTION_SPEC.md §8)
//
// Usage: npm run test:gpu            (every hardware adapter dawn.node lists)
//        PCZ_GPU_EXPECT="NAME,NAME" npm run test:gpu   (also reports named adapters that are missing as UNAVAILABLE)
//        PCZ_GPU_ONLY="NAME,NAME" npm run test:gpu     (attempts only these adapters; names not listed are UNAVAILABLE)
//
// 1. Lists adapters in a child process; listing never requests an adapter, which matters because requesting the WARP software
//    renderer crashes dawn.node 0.6.2
// 2. Rejects software adapters by name, and adapters on a backend outside the §8 allowlist (d3d12, vulkan, metal), never requesting them
// 3. Runs vitest.gpu.config.ts once per hardware adapter, in its own process, with PCZ_GPU_ADAPTER and PCZ_GPU_BACKEND set. The tests pass
//    Dawn's backend= option with the adapter name, so Dawn enumerates only that backend; dawn.node 0.6.2's GPUAdapterInfo has no
//    backend field, so this restriction, not a read-back, is what guarantees the backend after the request
// 4. PASSED only when the run exits 0 with every test passed and none failed, skipped or todo; a skipped test never counts
// 5. Compares the G10 digests across adapters: EXACT selections must agree; other differences are reported
// 6. Exits nonzero unless at least one hardware adapter PASSED and no attempted adapter FAILED or CRASHED

import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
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
    { cwd: root, stdio: 'inherit', env: { ...process.env, PCZ_GPU_ADAPTER: name, PCZ_GPU_BACKEND: backend, PCZ_GPU_REPORT_DIR: reportDir } },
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
  return { ...record, status, counts, failedFiles, failedTests: tests.filter((t) => t.status === 'failed').map((t) => t.title).slice(0, 20), slug };
}

function readNumerics(slug) {
  const dir = join(reportDir, slug);
  if (!existsSync(dir)) return {};
  return Object.fromEntries(readdirSync(dir).filter((f) => f.endsWith('.json')).map((f) => [f.replace(/\.json$/, ''), JSON.parse(readFileSync(join(dir, f), 'utf8'))]));
}

function compareAcrossAdapters(runs) {
  const digests = runs.filter((r) => r.status === 'PASSED' && r.numerics['g10-digest']).map((r) => ({ name: r.name, digest: r.numerics['g10-digest'] }));
  if (digests.length < 2) return { compared: digests.map((d) => d.name), note: 'fewer than two adapters passed, so no cross-adapter comparison was possible' };
  const [base, ...others] = digests;
  const out = { compared: digests.map((d) => d.name), workloads: 0, identicalResults: 0, identicalDiagnostics: 0, exactDisagreements: [], otherDifferences: [] };
  for (const [workload, a] of Object.entries(base.digest)) {
    out.workloads++;
    let sameResults = true;
    let sameDiag = true;
    for (const other of others) {
      const b = other.digest[workload];
      if (b === undefined) {
        out.exactDisagreements.push({ workload, adapter: other.name, detail: 'workload missing' });
        continue;
      }
      if (a.results !== b.results) {
        sameResults = false;
        const ra = JSON.parse(a.results);
        const rb = JSON.parse(b.results);
        ra.forEach((x, i) => {
          if (JSON.stringify(x) === JSON.stringify(rb[i])) return;
          const bothExact = a.classes[i] === 'EXACT' && b.classes[i] === 'EXACT';
          (bothExact ? out.exactDisagreements : out.otherDifferences).push({ workload, request: i, [base.name]: x, [other.name]: rb[i], classes: [a.classes[i], b.classes[i]] });
        });
      }
      if (a.diagHash !== b.diagHash) sameDiag = false;
    }
    if (sameResults) out.identicalResults++;
    if (sameDiag) out.identicalDiagnostics++;
  }
  out.otherDifferences = out.otherDifferences.slice(0, 50);
  return out;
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
  runs.push({ ...run, backend: adapter.backend, numerics: run.slug ? readNumerics(run.slug) : {} });
}
for (const name of expected) {
  if (!listing.adapters.some((a) => a.name === name)) runs.push({ name, status: 'UNAVAILABLE', detail: 'expected but not listed by dawn.node; untested' });
}

const crossAdapter = compareAcrossAdapters(runs);
const passed = runs.filter((r) => r.status === 'PASSED');
const broken = runs.filter((r) => r.status === 'FAILED' || r.status === 'CRASHED');
const crossFailure = Array.isArray(crossAdapter.exactDisagreements) && crossAdapter.exactDisagreements.length > 0;
const ok = passed.length > 0 && broken.length === 0 && !crossFailure;
const report = { stamp, node: process.version, listingError: listing.error, adapters: runs, crossAdapter, verdict: ok ? 'PASS' : 'FAIL' };
writeFileSync(join(reportDir, 'report.json'), JSON.stringify(report, null, 2));

console.log('\n=== GPU correctness report ===');
if (listing.error) console.log(`Adapter listing: ${listing.error}`);
for (const r of runs) {
  const c = r.counts ? `${r.counts.passed}/${r.counts.total} passed, ${r.counts.failed} failed, ${r.counts.skipped} skipped, ${r.counts.todo} todo` : r.detail;
  console.log(`${r.status.padEnd(18)} ${r.name} [${r.backend ?? '-'}]: ${c}`);
  const g05 = r.numerics?.g05?.total;
  if (g05) console.log(`${''.padEnd(19)}G5: ${g05.total} selections, ${g05.counts.EXACT} EXACT, ${g05.counts.NEAR_TIE} NEAR_TIE (${(100 * g05.nearTieProportion).toFixed(3)}%), ${g05.counts.FAIL} FAIL`);
  const g11 = r.numerics?.g11?.stats;
  if (g11) console.log(`${''.padEnd(19)}G11: ${g11.edgesMeasured} edges, max ρ q ${g11.maxRatio.q.toFixed(4)}, u ${g11.maxRatio.u.toFixed(4)}, score ${g11.maxRatio.score.toFixed(4)}`);
}
console.log(`Cross-adapter: ${JSON.stringify({ ...crossAdapter, otherDifferences: crossAdapter.otherDifferences?.length ?? 0 })}`);
console.log(`Verdict: ${report.verdict}${passed.length === 0 ? ' (no hardware adapter passed)' : ''}`);
console.log(`Report: ${join(reportDir, 'report.json')}`);
process.exit(ok ? 0 : 1);
