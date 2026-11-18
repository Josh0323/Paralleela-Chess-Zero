/**
 * G1 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): the Stage 1 fixture edge sets on real hardware
 *
 * Each fixture must take its predicted class: EXACT ones must pick the oracle edge; the two near-ties by construction must stay in A
 * Negative controls: mutants M1 (n + 1) and M6 (edge offset) must each produce at least one FAIL
 */

import { afterAll, describe, expect, it } from 'vitest';

import { serializeTree } from '../../src/gpu/snapshot.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { edgeOf, expanded } from '../helpers/gpu.js';
import { G1_FIXTURES, type SelectFixture } from '../helpers/gpu-select-fixtures.js';
import { ADAPTER, compareRun, expectNoFailures, mutantSelector, run, useGpu, writeReport, type MutantName } from './harness.js';

const gpu = useGpu();
const stats = new EquivalenceStats();
const outcomes: { name: string; classification: string; oracle: number; gpu: number; reasons: readonly string[] }[] = [];
afterAll(() => writeReport('g01', { stats: stats.toJSON(), outcomes }));

const treeOf = (fixture: SelectFixture) => serializeTree(expanded(fixture.edges.map(([a, p, n, w]) => edgeOf(a, p, n, w))));

describe(`G1 Stage 1 fixtures on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it.each(G1_FIXTURES)('$name: predicted $predicted', async (fixture) => {
    const result = await run(gpu.ctx(), treeOf(fixture), fixture.options, { nodes: [0], diagnostics: true });
    const local = new EquivalenceStats();
    const [comparison] = compareRun(treeOf(fixture), result, local);
    stats.add(comparison!);
    outcomes.push({ name: fixture.name, classification: comparison!.classification, oracle: comparison!.oracleIndex, gpu: comparison!.gpuIndex, reasons: comparison!.reasons });
    expectNoFailures(local, fixture.name);
    expect(comparison!.classification).toBe(fixture.predicted);
    if (fixture.predicted === 'EXACT') expect(comparison!.gpuIndex).toBe(comparison!.oracleIndex);
  });

  it.each(['M1', 'M6'] as MutantName[])('negative control %s produces at least one FAIL on the fixtures', async (m) => {
    const selector = await mutantSelector(gpu.ctx().device, m);
    const local = new EquivalenceStats();
    for (const fixture of G1_FIXTURES) {
      compareRun(treeOf(fixture), await run(gpu.ctx(), treeOf(fixture), fixture.options, { nodes: [0], selector }), local);
    }
    selector.dispose();
    expect(local.counts.FAIL, `${m} must be detected`).toBeGreaterThan(0);
  });
});
