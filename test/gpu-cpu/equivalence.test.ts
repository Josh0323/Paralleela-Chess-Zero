/**
 * EQ-1, FIX-1 and NOSKIP-1 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.1): the equivalence rule and the GPU test sources, checked on the CPU only
 */

import { describe, expect, it } from 'vitest';

import { selectPuctAction, type MoveId } from '../../src/index.js';
import { SELECT_STATUS } from '../../src/gpu/select.wgsl.js';
import { serializeTree, nodeActionEdges } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { G1_EXCLUDED, G1_FIXTURES, type EdgeSpec } from '../helpers/gpu-select-fixtures.js';
import { BOUND, ETA, U, analyzeNode, compareResult, errorRatios, selfConsistent } from '../helpers/equivalence.js';
import { edgeOf, expanded, expectGpuError } from '../helpers/gpu.js';

interface FileSystem {
  readFileSync(path: URL, encoding: 'utf8'): string;
  readdirSync(path: URL): string[];
}
const { readFileSync, readdirSync } = (await import('node:' + 'fs')) as FileSystem;

const treeOf = (edges: readonly EdgeSpec[]) => serializeTree(expanded(edges.map(([a, p, n, w]) => edgeOf(a, p, n, w))));
const ok = (localIndex: number, analysis: ReturnType<typeof analyzeNode>) => {
  const e = analysis.edges[localIndex]!;
  return { status: SELECT_STATUS.OK, localIndex, edgeSlot: e.slot, child: e.child, parentVisits: analysis.n, moveKey: e.key };
};

describe('FIX-1: the copied fixtures still reproduce Stage 1', () => {
  it.each(G1_FIXTURES)('$name selects $oracle and is predicted $predicted', (fixture) => {
    const tree = treeOf(fixture.edges);
    expect(selectPuctAction(nodeActionEdges(tree, 0), fixture.options).action).toBe(fixture.oracle);
    const analysis = analyzeNode(tree, buildSelectionTables(fixture.options, tree.maxVisitSum + 16), 0);
    expect(fixture.edges[analysis.oracle.index]![0]).toBe(fixture.oracle);
    expect(analysis.predicted).toBe(fixture.predicted);
  });

  it.each(G1_EXCLUDED)('$name cannot be represented on the GPU ($code)', ({ edges, options, code }) => {
    expectGpuError(() => {
      const tree = treeOf(edges);
      buildSelectionTables(options, tree.maxVisitSum + 1);
    }, code as 'bound-exceeded');
  });
});

describe('EQ-1: the §6.3 bound', () => {
  it('evaluates τ by hand for a visited and an unvisited edge', () => {
    const tree = treeOf([['e2e4', 0.5, 2, 0.5], ['g1f3', 0.5, 0, 0]]);
    const tables = buildSelectionTables({ exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: -0.5 }, 3);
    const a = analyzeNode(tree, tables, 0);
    const s = Math.fround(Math.sqrt(2));
    // e2e4: q = 0.25, u = 0.5·√2/3; g1f3: q = −0.5 (unvisited), u = 0.5·√2
    const [visited, unvisited] = a.edges;
    expect(visited!.tau).toBeCloseTo(BOUND.qVisited * U * 0.25 + BOUND.u * U * visited!.u64 + (4.1 + 1.03 * (s + 2)) * ETA, 25);
    expect(unvisited!.tau).toBeCloseTo(BOUND.qUnvisited * U * 0.5 + BOUND.u * U * unvisited!.u64 + (4.1 + 1.03 * (s + 2)) * ETA, 25);
    expect(visited!.boundQ).toBeCloseTo(6.05 * U * 0.25 + 2.01 * ETA, 25);
    expect(unvisited!.boundQ).toBeCloseTo(U * 0.5 + ETA, 25);
    expect(BOUND).toEqual({ qVisited: 7.06, qUnvisited: 2.01, u: 11.1, componentQVisited: 6.05, componentU: 10.08 });
  });
});

describe('EQ-1: the admissible set and the classification', () => {
  const options = { exploration: { kind: 'constant' as const, cPuct: 1 }, unvisitedValue: 0 };
  const analyze = (edges: readonly EdgeSpec[], opts = options) => {
    const tree = treeOf(edges);
    return analyzeNode(tree, buildSelectionTables(opts, tree.maxVisitSum + 1), 0);
  };

  it('D1: a gap above τ_b + τ_j gives |A| = 1, so only the oracle edge is EXACT and anything else FAILs', () => {
    const a = analyze([['e2e4', 0.5, 2, 1], ['d2d4', 0.5, 2, -1]]);
    expect([a.predicted, [...a.admissible.keys()]]).toEqual(['EXACT', [0]]);
    expect(compareResult(a, ok(0, a)).classification).toBe('EXACT');
    expect(compareResult(a, ok(1, a)).classification).toBe('FAIL');
  });

  it('D2 at n = 0: the f32 prior order, then the key, decide with certainty', () => {
    expect(analyze([['a2a3', 0.1, 0, 0], ['e2e4', 0.6, 0, 0], ['d2d4', 0.3, 0, 0]]).predicted).toBe('EXACT');
    expect(analyze([['h2h3', 0.5, 0, 0], ['a2a3', 0.5, 0, 0]]).predicted).toBe('EXACT');
  });

  it('a prior that differs only in f64 is a PRIOR_F32_COLLISION near-tie, and the GPU may take either edge', () => {
    const a = analyze([['h2h3', 0.5 + 1e-12, 0, 0], ['a2a3', 0.5 - 1e-12, 0, 0]]);
    expect(a.oracle.index).toBe(0);
    expect(a.predicted).toBe('NEAR_TIE');
    expect(a.admissible.get(1)).toBe('PRIOR_F32_COLLISION');
    const differ = compareResult(a, ok(1, a));
    expect([differ.classification, differ.reasons]).toEqual(['NEAR_TIE', ['PRIOR_F32_COLLISION']]);
    expect(compareResult(a, ok(0, a)).classification).toBe('NEAR_TIE');
  });

  it('identical f32 inputs with f64 totals one ulp apart are a SCORE_WITHIN_TAU near-tie', () => {
    const a = analyze([['a2a3', 0.5, 1, 0.5], ['b2b3', 0.5, 1, 0.5 + 2 ** -53]]);
    expect([a.oracle.index, a.predicted, a.admissible.get(0)]).toEqual([1, 'NEAR_TIE', 'SCORE_WITHIN_TAU']);
  });

  it('identical f32 inputs that match exactly are decided by the key with certainty', () => {
    expect(analyze([['b2b3', 0.4, 2, 1], ['a2a3', 0.4, 2, 1], ['c2c3', 0.2, 0, 0]]).predicted).toBe('EXACT');
  });

  it('a subnormal prior makes the tie SUBNORMAL_PRIOR', () => {
    const a = analyze([['a2a3', 1e-40, 1, 0.5], ['b2b3', 2e-40, 1, 0.5], ['c2c3', 1 - 3e-40, 1, -1]]);
    expect(a.predicted).toBe('NEAR_TIE');
    expect([...a.admissible.values()]).toContain('SUBNORMAL_PRIOR');
  });

  it('integer mismatches are failures whatever the selection', () => {
    const a = analyze([['e2e4', 0.5, 2, 1], ['d2d4', 0.5, 2, -1]]);
    const good = ok(0, a);
    for (const bad of [{ ...good, status: 1 }, { ...good, parentVisits: 5 }, { ...good, edgeSlot: 1 }, { ...good, child: 99 }, { ...good, moveKey: 1 }, { ...good, localIndex: 7 }]) {
      expect(compareResult(a, bad).classification).toBe('FAIL');
    }
  });

  it('self-consistency follows the strict order of the GPU values, and the ratios divide by the bounds', () => {
    const a = analyze([['e2e4', 0.5, 2, 1], ['d2d4', 0.5, 2, -1]]);
    const diag = new Float32Array(a.edges.flatMap((e) => [e.q64, e.u64, e.s64]));
    expect(selfConsistent(a, diag, 0, 0)).toBe(true);
    expect(selfConsistent(a, diag, 0, 1)).toBe(false);
    for (const r of errorRatios(a, diag, 0)) expect(Math.max(r.q, r.u, r.score)).toBeLessThan(1);
    diag[2] = a.edges[0]!.s64 + 2 * a.edges[0]!.tau + 1e-3;
    expect(errorRatios(a, diag, 0)[0]!.score).toBeGreaterThan(1);
  });

  it('breaks a promotion tie by canonical MoveId order, which the key preserves', () => {
    const a = analyze([['e7e8q', 0.5, 0, 0], ['e7e8n', 0.5, 0, 0]]);
    expect(a.oracle.action).toBe('e7e8n' as MoveId);
    expect(a.edges[1]!.key).toBeLessThan(a.edges[0]!.key);
    expect(a.predicted).toBe('EXACT');
  });
});

describe('NOSKIP-1: the GPU suite skips nothing', () => {
  it('contains no skip, skipIf, runIf, todo or only', () => {
    const dir = new URL('../gpu/', import.meta.url);
    const files = readdirSync(dir).filter((f) => f.endsWith('.ts'));
    expect(files.some((f) => f.endsWith('.gpu-test.ts'))).toBe(true);
    for (const file of files) {
      const text = readFileSync(new URL(file, dir), 'utf8');
      expect(/\.(skip|skipIf|runIf|todo|only)\b/.test(text), file).toBe(false);
    }
  });
});
