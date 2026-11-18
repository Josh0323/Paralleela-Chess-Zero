/**
 * G10 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): determinism
 *
 * Every shared workload runs three times with diagnostics: results and diagnostic bits must be identical each time
 * A digest of each workload (its results and an FNV-1a hash of the diagnostic bytes) is written for the runner, which compares
 * adapters: EXACT selections must agree across adapters, and other differences are reported rather than failed
 */

import { afterAll, describe, expect, it } from 'vitest';

import { EquivalenceStats } from '../helpers/equivalence.js';
import { ADAPTER, compareRun, expectNoFailures, run, useGpu, writeReport } from './harness.js';
import { workloads } from './workloads.js';

const gpu = useGpu();
const digest: Record<string, { results: string; diagHash: string; classes: string[] }> = {};
afterAll(() => writeReport('g10-digest', digest));

function fnv1a(bytes: Uint8Array): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i]!, 0x01000193) >>> 0;
  return h.toString(16).padStart(8, '0');
}

describe(`G10 determinism on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('gives bit-identical results and diagnostics in three runs of every workload', async () => {
    gpu.ctx();
    const list = await workloads();
    expect(list.length).toBeGreaterThan(80);
    for (const w of list) {
      const runs = [];
      for (let i = 0; i < 3; i++) runs.push(await run(gpu.ctx(), w.tree, w.options, { tables: w.tables, diagnostics: true }));
      const results = runs.map((r) => JSON.stringify(r.batch.results));
      const diags = runs.map((r) => fnv1a(new Uint8Array(r.batch.diagnostics!.buffer, r.batch.diagnostics!.byteOffset, r.batch.diagnostics!.byteLength)));
      expect(new Set(results).size, `${w.name}: results`).toBe(1);
      expect(new Set(diags).size, `${w.name}: diagnostics`).toBe(1);
      for (let i = 1; i < 3; i++) expect(runs[i]!.batch.diagnostics).toEqual(runs[0]!.batch.diagnostics);
      const stats = new EquivalenceStats();
      const classes = compareRun(w.tree, runs[0]!, stats).map((c) => c.classification);
      expectNoFailures(stats, w.name);
      digest[w.name] = { results: results[0]!, diagHash: diags[0]!, classes };
    }
  });
});
