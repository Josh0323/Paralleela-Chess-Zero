/**
 * The P5 lean CPU baseline (test/helpers/lean-select.ts) selects exactly what Stage 1 selectPuctAction selects,
 * and the benchmark's measurement-order rotation is reproducible (docs/MILESTONE2_GPU_SELECTION_SPEC.md §15.1)
 */

import { describe, expect, it } from 'vitest';

import { selectPuctAction, type PuctOptions } from '../../src/index.js';
import { nodeActionEdges, serializeTree, type IndexedTree } from '../../src/gpu/snapshot.js';
import { measurementOrders } from '../helpers/bench-order.js';
import { edgeOf, expanded } from '../helpers/gpu.js';
import { G1_FIXTURES } from '../helpers/gpu-select-fixtures.js';
import { buildLeanTree, leanSelect } from '../helpers/lean-select.js';
import { expandedNodes } from '../gpu/harness.js';
import { QUERY_OPTIONS, SCHEDULES, VISIT_TOTALS, fixtureTrees, largeTree, nodeWithVisits, randomTrees, wideNode } from '../gpu/trees.js';

/** Number of expanded nodes whose lean pick equals Stage 1's index, and the first mismatch if any */
function compare(tree: IndexedTree, options: PuctOptions): { nodes: number; mismatch: string | null } {
  const lean = buildLeanTree(tree, options);
  let nodes = 0;
  for (const node of expandedNodes(tree)) {
    const reference = selectPuctAction(nodeActionEdges(tree, node), options).index;
    const got = leanSelect(lean, node);
    if (got !== reference) return { nodes, mismatch: `node ${node}: lean ${got}, Stage 1 ${reference}` };
    nodes++;
  }
  return { nodes, mismatch: null };
}

describe('lean CPU baseline: same selection semantics as Stage 1', () => {
  it('matches every G1 fixture, including the exact-tie and one-ulp cases', () => {
    for (const f of G1_FIXTURES) {
      const tree = serializeTree(expanded(f.edges.map(([a, p, n, w]) => edgeOf(a, p, n, w))));
      const lean = buildLeanTree(tree, f.options);
      expect(tree.edgeAction[leanSelect(lean, 0)], f.name).toBe(f.oracle);
    }
  });

  it('matches every schedule at the G4 visit totals, and wide nodes won by prior or by Q', () => {
    for (const [name, options] of SCHEDULES) {
      for (const n of VISIT_TOTALS) expect(compare(nodeWithVisits(n), options).mismatch, `${name}, n = ${n}`).toBeNull();
    }
    for (const width of [257, 600, 4096]) {
      for (const winner of [0, 255, 256, width - 1]) {
        for (const byQ of [false, true]) expect(compare(wideNode(width, winner, byQ), QUERY_OPTIONS[0]![1]).mismatch, `${width}/${winner}/${byQ}`).toBeNull();
      }
    }
  });

  it('matches every expanded node of real search trees under the three G5 option sets', async () => {
    const trees = [...(await fixtureTrees([10, 100])), ...(await randomTrees(10)), ...(await largeTree())];
    let total = 0;
    for (const { name, tree } of trees) {
      for (const [optionsName, options] of QUERY_OPTIONS) {
        const { nodes, mismatch } = compare(tree, options);
        expect(mismatch, `${name} / ${optionsName}`).toBeNull();
        total += nodes;
      }
    }
    expect(total).toBeGreaterThan(3000);
    // Growing the SerialMcts trees takes several seconds
  }, 120_000);

  it('rejects tables shorter than the snapshot needs', () => {
    const tree = nodeWithVisits(10);
    expect(() => buildLeanTree(tree, QUERY_OPTIONS[0]![1], 10)).toThrow();
  });
});

describe('benchmark measurement-order rotation', () => {
  const methods = ['cpuReference', 'cpuLean', 'gpuEndToEnd', 'gpuPhases'] as const;

  it('is reproducible for a seed and gives a permutation per repetition', () => {
    const a = measurementOrders(42, 50, methods);
    expect(measurementOrders(42, 50, methods)).toEqual(a);
    expect(a).toHaveLength(50);
    for (const order of a) expect([...order].sort()).toEqual([...methods].sort());
  });

  it('varies the order across repetitions and seeds, and puts every method first at least once', () => {
    const a = measurementOrders(42, 50, methods);
    expect(new Set(a.map((o) => o.join())).size).toBeGreaterThan(5);
    expect(measurementOrders(43, 50, methods)).not.toEqual(a);
    for (const m of methods) expect(a.some((o) => o[0] === m), m).toBe(true);
  });
});
