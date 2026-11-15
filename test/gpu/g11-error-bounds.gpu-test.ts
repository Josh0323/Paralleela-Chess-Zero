/**
 * G11 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §6.3, §9.3): measured float32 error against the frozen bound, and self-consistency
 *
 * For every edge of every shared workload, ρ = |x32 − x64| / bound for q, u and score must be at most 1; the bound constants are
 * the §6.3 values fixed before any G-test ran and are never adjusted here
 * Self-consistency: the GPU's pick equals the strict-order argmax of its own f32 scores, priors and keys
 * The table check confirms on hardware that the kernel read C[n] and S[n] exactly as built (TBL-1 checks them on the CPU)
 */

import { afterAll, describe, expect, it } from 'vitest';

import { EquivalenceStats } from '../helpers/equivalence.js';
import { ADAPTER, compareRun, expectNoFailures, run, useGpu, writeReport } from './harness.js';
import { workloads } from './workloads.js';

const gpu = useGpu();
const stats = new EquivalenceStats();
const worst: { workload: string; component: string; ratio: number }[] = [];
afterAll(() => writeReport('g11', { stats: stats.toJSON(), worst: worst.sort((a, b) => b.ratio - a.ratio).slice(0, 10) }));

describe(`G11 error bounds on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('keeps every q, u and score error within its §6.3 bound, and every pick self-consistent', async () => {
    gpu.ctx();
    for (const w of await workloads()) {
      const local = new EquivalenceStats();
      compareRun(w.tree, await run(gpu.ctx(), w.tree, w.options, { tables: w.tables, diagnostics: true }), local);
      expectNoFailures(local, w.name);
      for (const component of ['q', 'u', 'score'] as const) worst.push({ workload: w.name, component, ratio: local.maxRatio[component] });
      stats.merge(local);
    }
    expect(stats.edgesMeasured).toBeGreaterThan(10_000);
    expect(stats.selfConsistencyChecks).toBe(stats.total);
    expect(stats.maxRatio.q, 'largest q error / bound').toBeLessThanOrEqual(1);
    expect(stats.maxRatio.u, 'largest u error / bound').toBeLessThanOrEqual(1);
    expect(stats.maxRatio.score, 'largest score error / τ').toBeLessThanOrEqual(1);
  });

  it('reads C[n] and S[n] at the GPU-computed n: an unvisited edge has u = C[n]·((P·S[n]) / 1) within the A2 division allowance', async () => {
    gpu.ctx();
    const list = await workloads();
    let bitExact = 0;
    let checked = 0;
    for (const w of list.filter((x) => x.name.startsWith('G4'))) {
      const result = await run(gpu.ctx(), w.tree, w.options, { tables: w.tables, diagnostics: true });
      const n = result.batch.results[0]!.parentVisits;
      const d = result.batch.diagnostics!;
      // Edge 2 (g1f3) is always unvisited. The products are correctly rounded (A1); the division by 1.0 is only guaranteed
      // within 2.5 ULP (A2), so the check allows 5u relative for it plus one rounding of the last product, and records exactness
      const m1 = Math.fround(Math.fround(0.2) * w.tables.packed[w.tables.length + n]!);
      const expected = Math.fround(w.tables.packed[n]! * m1);
      const got = d[2 * 3 + 1]!;
      expect(Math.abs(got - expected), `${w.name}: u = ${got}, expected ${expected}`).toBeLessThanOrEqual(6.1 * 2 ** -24 * Math.abs(expected) + 2 ** -126);
      checked++;
      if (got === expected) bitExact++;
      // At n = 0, S[0] = 0 makes P · S exactly +0, so every u is 0
      if (n === 0) for (let i = 0; i < 3; i++) expect(d[i * 3 + 1]).toBe(0);
    }
    worst.push({ workload: `table reads bit-exact ${bitExact} of ${checked}`, component: 'info', ratio: 0 });
    expect(checked).toBe(7 * 8);
  });
});
