/**
 * G4 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): constant and dynamic exploration schedules across parent visit totals
 *
 * One synthetic node per n ∈ {0, 1, 2, 3, 15, 16, 799, 2^20 − 1}: edge A takes ⌈n/2⌉ visits with Q = 0.3, edge B ⌊n/2⌋ visits
 * with Q = −0.1, edge C is unvisited; priors are 0.5, 0.3, 0.2. Tables are longer than any n (1024, or 2^20 for the largest n),
 * so neither M1 nor M5 is hidden by clamping
 * Every case must be EXACT. Negative controls: M1 (n + 1) and M5 (C[0] for every n) must each produce at least one FAIL
 */

import { afterAll, describe, expect, it } from 'vitest';

import { MAX_TABLE_LENGTH } from '../../src/gpu/layout.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { ADAPTER, compareRun, expectNoFailures, mutantSelector, run, useGpu, writeReport, type MutantName } from './harness.js';
import { SCHEDULES, SENSITIVITY, VISIT_TOTALS, nodeWithVisits } from './trees.js';

const gpu = useGpu();
const stats = new EquivalenceStats();
const outcomes: { schedule: string; n: number; classification: string; oracle: number; gpu: number }[] = [];
afterAll(() => writeReport('g04', { stats: stats.toJSON(), outcomes }));

const tableLength = (n: number) => (n < 1024 ? 1024 : MAX_TABLE_LENGTH);

describe(`G4 exploration schedules on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it.each(SCHEDULES)('%s: EXACT at every n', async (name, options) => {
    const local = new EquivalenceStats();
    for (const n of VISIT_TOTALS) {
      const tree = nodeWithVisits(n);
      const tables = buildSelectionTables(options, tableLength(n));
      const [c] = compareRun(tree, await run(gpu.ctx(), tree, options, { nodes: [0], tables, diagnostics: true }), local);
      outcomes.push({ schedule: name, n, classification: c!.classification, oracle: c!.oracleIndex, gpu: c!.gpuIndex });
      expect(`${name}, n = ${n}: ${c!.classification}`).toBe(`${name}, n = ${n}: EXACT`);
    }
    stats.merge(local);
    expectNoFailures(local, name);
  });

  // The visit-total nodes above are dominated by one edge whatever n or C is, so they cannot reveal M1 or M5;
  // the sensitivity nodes are built so the real kernel and the mutant pick different edges with wide margins
  it.each(SENSITIVITY)('$name: EXACT under the real kernel, with the designed winner', async ({ tree, options, winner }) => {
    const local = new EquivalenceStats();
    const [c] = compareRun(tree, await run(gpu.ctx(), tree, options, { nodes: [0], tables: buildSelectionTables(options, 1024), diagnostics: true }), local);
    stats.merge(local);
    expectNoFailures(local, 'sensitivity node');
    expect([c!.classification, c!.gpuIndex]).toEqual(['EXACT', winner]);
  });

  it.each(SENSITIVITY)('negative control $mutant produces a FAIL on the $name', async ({ mutant, tree, options }) => {
    const selector = await mutantSelector(gpu.ctx().device, mutant as MutantName);
    const local = new EquivalenceStats();
    compareRun(tree, await run(gpu.ctx(), tree, options, { nodes: [0], tables: buildSelectionTables(options, 1024), selector }), local);
    selector.dispose();
    expect(local.counts.FAIL, `${mutant} must be detected`).toBe(1);
  });
});
