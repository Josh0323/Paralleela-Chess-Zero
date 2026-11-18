/**
 * G5 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): every expanded node of real SerialMcts trees, under three option sets
 *
 * Trees: F1–F6 at budgets 1, 10, 100, 800, and 50 seeded random positions (test/gpu/trees.ts)
 * Rule: every unambiguous case EXACT, every near-tie inside A with its reason, zero FAIL; near-tie counts are reported, with no ceiling
 * Negative controls: M1, M2 and M6 must each produce at least one FAIL on the fixture trees
 */

import { afterAll, describe, expect, it } from 'vitest';

import { EquivalenceStats } from '../helpers/equivalence.js';
import { ADAPTER, compareRun, expandedNodes, expectNoFailures, mutantSelector, run, useGpu, writeReport, type MutantName } from './harness.js';
import { QUERY_OPTIONS, fixtureTrees, randomTrees } from './trees.js';

const gpu = useGpu();
const byOptions = new Map<string, EquivalenceStats>(QUERY_OPTIONS.map(([name]) => [name, new EquivalenceStats()]));
const trees: { name: string; nodes: number; expanded: number }[] = [];
afterAll(() =>
  writeReport('g05', {
    trees,
    byOptions: Object.fromEntries([...byOptions].map(([name, s]) => [name, s.toJSON()])),
    total: (() => {
      const all = new EquivalenceStats();
      for (const s of byOptions.values()) all.merge(s);
      return all.toJSON();
    })(),
  }),
);

describe(`G5 real search trees on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('F1–F6 at budgets 1, 10, 100 and 800, every expanded node, three option sets', async () => {
    gpu.ctx();
    for (const { name, tree } of await fixtureTrees()) {
      trees.push({ name, nodes: tree.nodeCount, expanded: expandedNodes(tree).length });
      for (const [optionsName, options] of QUERY_OPTIONS) {
        const local = new EquivalenceStats();
        compareRun(tree, await run(gpu.ctx(), tree, options), local);
        byOptions.get(optionsName)!.merge(local);
        expectNoFailures(local, `${name} / ${optionsName}`);
      }
    }
  });

  it('50 seeded random positions, every expanded node, three option sets', async () => {
    gpu.ctx();
    for (const { name, tree } of await randomTrees()) {
      trees.push({ name, nodes: tree.nodeCount, expanded: expandedNodes(tree).length });
      for (const [optionsName, options] of QUERY_OPTIONS) {
        const local = new EquivalenceStats();
        compareRun(tree, await run(gpu.ctx(), tree, options), local);
        byOptions.get(optionsName)!.merge(local);
        expectNoFailures(local, `${name} / ${optionsName}`);
      }
    }
  });

  it('covered every query option set and a meaningful number of nodes', () => {
    for (const [name, s] of byOptions) {
      expect(s.total, name).toBeGreaterThan(1000);
      expect(s.counts.FAIL, name).toBe(0);
    }
  });

  const mutantRecord: Record<string, { fails: number; compared: number }> = {};
  afterAll(() => writeReport('g05-mutants', mutantRecord));

  it.each(['M1', 'M2', 'M6'] as MutantName[])('negative control %s produces at least one FAIL on the G5 trees', async (m) => {
    const selector = await mutantSelector(gpu.ctx().device, m);
    const local = new EquivalenceStats();
    // Every G5 tree under every query option set; M2 can only differ where unvisitedValue ≠ 0 (the third set)
    for (const { tree } of [...(await fixtureTrees()), ...(await randomTrees())]) {
      for (const [, options] of QUERY_OPTIONS) {
        if (m === 'M2' && options.unvisitedValue === 0) continue;
        compareRun(tree, await run(gpu.ctx(), tree, options, { selector }), local);
      }
    }
    selector.dispose();
    mutantRecord[m] = { fails: local.counts.FAIL, compared: local.total };
    expect(local.counts.FAIL, `${m} must be detected`).toBeGreaterThan(0);
  });
});
