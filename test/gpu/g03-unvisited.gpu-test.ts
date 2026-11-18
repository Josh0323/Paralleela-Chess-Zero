/**
 * G3 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): unvisitedValue ∈ {−1, −0.5, 0, 0.1, 0.5, 1}
 *
 * The synthetic node is built so that the decision depends on unvisitedValue: with c_puct = 1 and n = 2,
 * the visited edge scores 0.1 + 0.5·√2/3 ≈ 0.336 and the unvisited ones v + 0.3·√2 ≈ v + 0.424 and v + 0.2·√2 ≈ v + 0.283
 * Real search trees are also queried with each value; as curated fixtures (§7.4) every selection must be EXACT. Negative control: M2 (unvisited q = 0) must produce at least one FAIL
 */

import { afterAll, describe, expect, it } from 'vitest';

import type { PuctOptions } from '../../src/index.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { edgeOf, expanded } from '../helpers/gpu.js';
import { ADAPTER, compareRun, expectAllExact, expectNoFailures, mutantSelector, run, useGpu, writeReport } from './harness.js';
import { fixtureTrees } from './trees.js';

const gpu = useGpu();
const stats = new EquivalenceStats();
afterAll(() => writeReport('g03', { stats: stats.toJSON() }));

const VALUES = [-1, -0.5, 0, 0.1, 0.5, 1];
const NODE = serializeTree(expanded([edgeOf('e2e4', 0.5, 2, 0.2), edgeOf('d2d4', 0.3), edgeOf('g1f3', 0.2)]));
const options = (v: number): PuctOptions => ({ exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: v });

describe(`G3 unvisited values on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it.each(VALUES)('synthetic node, unvisitedValue %s: EXACT', async (v) => {
    const local = new EquivalenceStats();
    const [c] = compareRun(NODE, await run(gpu.ctx(), NODE, options(v), { nodes: [0], diagnostics: true }), local);
    stats.add(c!);
    expectNoFailures(local, `v = ${v}`);
    expect([c!.classification, c!.gpuIndex]).toEqual(['EXACT', v <= -0.5 ? 0 : 1]);
  });

  it.each(VALUES)('real fixture trees at budget 100, unvisitedValue %s: all EXACT', async (v) => {
    const local = new EquivalenceStats();
    for (const { tree } of await fixtureTrees([100])) compareRun(tree, await run(gpu.ctx(), tree, options(v)), local);
    stats.merge(local);
    expectAllExact(local, `trees, v = ${v}`);
  });

  it('negative control M2 produces at least one FAIL', async () => {
    const selector = await mutantSelector(gpu.ctx().device, 'M2');
    const local = new EquivalenceStats();
    compareRun(NODE, await run(gpu.ctx(), NODE, options(-1), { nodes: [0], selector }), local);
    selector.dispose();
    expect(local.counts.FAIL).toBeGreaterThan(0);
  });
});
