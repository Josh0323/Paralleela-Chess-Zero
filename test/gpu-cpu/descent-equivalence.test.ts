/**
 * EQ-2 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.1): the τ′ bound and the virtual-loss classifier, on hand-built cases
 *
 * τ′ must equal Milestone 2's τ exactly when k = 0, so the Milestone 2 classifier (test/helpers/equivalence.ts) is the reference there
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, createEdgeStats, createRng, type PuctOptions } from '../../src/index.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import type { TreeEdge } from '../../src/mcts/node.js';
import { BOUND_VL, analyzeStep, classifyStep, edgeBounds, emulateKernelStep, priorFlags } from '../helpers/descent-reference.js';
import { ETA, U, analyzeNode } from '../helpers/equivalence.js';
import { edgeOf, expanded } from '../helpers/gpu.js';

const CONSTANT: PuctOptions = { exploration: { kind: 'constant', cPuct: 1.5 }, unvisitedValue: -0.25 };
const tables = buildSelectionTables(CONSTANT, 64);

const treeEdge = (action: string, prior: number, visits = 0, totalValue = 0): TreeEdge => ({
  action: action as TreeEdge['action'],
  stats: createEdgeStats({ prior, visits, totalValue }),
  child: null,
});

describe('EQ-2 τ′ and the virtual-loss classifier', () => {
  it('τ′ = τ and the admissible set equals Milestone 2\'s when no edge holds virtual loss', () => {
    const specs: [string, number, number, number][] = [
      ['e2e4', 0.4, 5, 1.5],
      ['d2d4', 0.3, 3, -0.75],
      ['g1f3', 0.2, 0, 0],
      ['c2c4', 0.1, 1, 0.5],
    ];
    const snap = serializeTree(expanded(specs.map(([a, p, n, w]) => edgeOf(a, p, n, w))));
    const m2 = analyzeNode(snap, tables, 0);
    const ours = analyzeStep(specs.map(([a, p, n, w]) => treeEdge(a, p, n, w)), new Map(), CONSTANT, tables);
    expect(ours.oracle.index).toBe(m2.oracle.index);
    expect(ours.n).toBe(m2.n);
    expect(ours.edges.map((e) => e.tau)).toEqual(m2.edges.map((e) => e.tau));
    expect(ours.edges.map((e) => e.boundQ)).toEqual(m2.edges.map((e) => e.boundQ));
    expect(ours.edges.map((e) => e.boundU)).toEqual(m2.edges.map((e) => e.boundU));
    expect([...ours.admissible]).toEqual([...m2.admissible]);
  });

  it('evaluates τ′ by hand for an edge with k ≥ 1', () => {
    // W = 0.5, N = 3, k = 2: W′ = −1.5, N′ = 5, q = −0.3
    const e = { k: 2, visits: 3, totalValue: 0.5, q64: -0.3, u64: 0.125 };
    const c32 = 1.5;
    const s32 = Math.fround(Math.sqrt(7));
    const b = edgeBounds(e, -0.25, c32, s32);
    const cs = c32 * (s32 + 2);
    expect(b.tau).toBe(7.06 * U * 0.3 + 1.02 * U * (0.5 / 5) + 11.1 * U * 0.125 + (5.2 + 1.03 * cs) * ETA);
    expect(b.boundQ).toBe(6.05 * U * 0.3 + 1.01 * U * (0.5 / 5) + 3.02 * ETA);
    expect(b.boundU).toBe(10.08 * U * 0.125 + 1.01 * cs * ETA + ETA);
    expect(BOUND_VL).toMatchObject({ qVisited: 7.06, qW: 1.02, u: 11.1, absVl: 5.2 });
  });

  it('treats an edge with N = 0 and k ≥ 1 as visited: q = −1, not the unvisited value', () => {
    const a = treeEdge('a2a3', 0.5);
    const b = treeEdge('b2b3', 0.5, 2, 1);
    const step = analyzeStep([a, b], new Map([[a, 1]]), CONSTANT, tables);
    expect(step.n).toBe(3);
    expect(step.edges[0]!.q64).toBe(-1);
    expect(step.edges[0]!.k).toBe(1);
    expect(step.edges[1]!.q64).toBe(0.5);
  });

  it('structural ties require equal k: equal inputs and k are broken by key, so the pick is EXACT', () => {
    const a = treeEdge('a2a3', 0.5, 2, 0.5);
    const b = treeEdge('b2b3', 0.5, 2, 0.5);
    const tied = analyzeStep([a, b], new Map([[a, 1], [b, 1]]), CONSTANT, tables);
    expect(tied.admissible.size).toBe(1);
    expect(tied.oracle.index).toBe(0);
    expect(classifyStep(tied, 0).classification).toBe('EXACT');
    expect(classifyStep(tied, 1).classification).toBe('FAIL');
  });

  it('virtual loss separates otherwise identical edges by more than τ′', () => {
    const a = treeEdge('a2a3', 0.5, 2, 0.5);
    const b = treeEdge('b2b3', 0.5, 2, 0.5);
    const step = analyzeStep([a, b], new Map([[a, 1]]), CONSTANT, tables);
    expect(step.oracle.index).toBe(1);
    expect(step.predicted).toBe('EXACT');
    expect(classifyStep(step, 0).classification).toBe('FAIL');
  });

  it('with n′ = 0 every score ties and the larger prior, then the smaller key, wins exactly', () => {
    const edges = [treeEdge('h2h3', 0.3), treeEdge('a2a3', 0.3), treeEdge('b2b3', 0.4)];
    const step = analyzeStep(edges, new Map(), CONSTANT, tables);
    expect(step.n).toBe(0);
    expect(step.oracle.index).toBe(2);
    expect(step.predicted).toBe('EXACT');
    const equal = analyzeStep([treeEdge('h2h3', 0.5), treeEdge('a2a3', 0.5)], new Map(), CONSTANT, tables);
    expect(equal.oracle.index).toBe(1);
    expect(equal.predicted).toBe('EXACT');
  });

  it('reports a NEAR_TIE when scores differ by less than τ′, and classifies both picks as admissible', () => {
    const a = treeEdge('a2a3', 0.5, 4, 1);
    const b = treeEdge('b2b3', 0.5, 4, 1 + 2 ** -40);
    const step = analyzeStep([a, b], new Map(), CONSTANT, tables);
    expect(step.predicted).toBe('NEAR_TIE');
    expect(classifyStep(step, 0).classification).toBe('NEAR_TIE');
    expect(classifyStep(step, 1).classification).toBe('NEAR_TIE');
    expect(classifyStep(step, step.oracle.index).agrees).toBe(true);
    expect(classifyStep(step, 1 - step.oracle.index).agrees).toBe(false);
  });

  it('refuses a step whose n′ is outside the tables', () => {
    const small = buildSelectionTables(CONSTANT, 3);
    expect(() => analyzeStep([treeEdge('a2a3', 1, 3, 0)], new Map(), CONSTANT, small)).toThrow(/outside the tables/);
  });
});

describe('EQ-3 the §17.2 ambiguity criterion (Revision 1)', () => {
  const PUCTS: PuctOptions[] = [
    { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 },
    { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 },
    { exploration: { kind: 'constant', cPuct: 2.5 }, unvisitedValue: -0.25 },
  ];
  const ACTIONS = ['a2a3', 'a2a4', 'b2b3', 'b2b4', 'c2c3', 'c2c4', 'd2d3', 'd2d4', 'e2e3', 'e2e4', 'f2f3', 'f2f4', 'g2g3', 'g2g4', 'h2h3', 'h2h4'];

  it('flags the exact tie seen at the fifty-move root (P = 3/87, N = 2 vs P = 5/87, N = 4, W = 0)', () => {
    // The third edge has W = 0 and u = C·S·(79/87)/80 < C·S/87, so the tied pair is on top
    const t = buildSelectionTables(PUCTS[0]!, 128);
    const edges = [treeEdge('a1a6', 3 / 87, 2, 0), treeEdge('a1f1', 5 / 87, 4, 0), treeEdge('g6g5', 79 / 87, 79, 0)];
    const emu = emulateKernelStep(edges, new Map(), PUCTS[0]!, t);
    const oracle = analyzeStep(edges, new Map(), PUCTS[0]!, t);
    expect([0, 1]).toContain(oracle.oracle.index);
    expect(emu.ambiguous).toBe(true);
  });

  it('flags a near-tie (W differing by 2^-40) and a tie created by virtual loss', () => {
    const near = [treeEdge('a2a3', 0.5, 4, 1), treeEdge('b2b3', 0.5, 4, 1 + 2 ** -40)];
    expect(emulateKernelStep(near, new Map(), CONSTANT, tables).ambiguous).toBe(true);
    // a: N = 0 with k = 1 (q = −1); b: N = 1, W = −1 (q = −1); equal priors, so equal real scores, not safely tied
    const a = treeEdge('a2a3', 0.5, 0, 0);
    const b = treeEdge('b2b3', 0.5, 1, -1);
    expect(emulateKernelStep([a, b], new Map([[a, 1]]), CONSTANT, tables).ambiguous).toBe(true);
  });

  it('does not flag a clear winner, nor n′ = 0 without prior flags, nor safe ties; flags n′ = 0 with a prior collision', () => {
    const clear = [treeEdge('a2a3', 0.7, 3, 2.5), treeEdge('b2b3', 0.3, 3, -2.5)];
    expect(emulateKernelStep(clear, new Map(), CONSTANT, tables).ambiguous).toBe(false);
    const fresh = [treeEdge('a2a3', 0.25), treeEdge('b2b3', 0.25), treeEdge('c2c3', 0.5)];
    expect(emulateKernelStep(fresh, new Map(), CONSTANT, tables)).toMatchObject({ ambiguous: false, pick: 2, n: 0 });
    // Safe tie: two unvisited edges with the same prior beside a visited edge (n′ ≥ 1)
    const safe = [treeEdge('a2a3', 0.4), treeEdge('b2b3', 0.4), treeEdge('c2c3', 0.2, 1, -1)];
    const step = emulateKernelStep(safe, new Map(), CONSTANT, tables);
    expect(step.n).toBe(1);
    expect(step.ambiguous).toBe(false);
    expect(step.pick).toBe(analyzeStep(safe, new Map(), CONSTANT, tables).oracle.index);
    // Two f64 priors that share one f32 value set PRIOR_F32_COLLISION, so n′ = 0 is ambiguous
    const p = 0.25;
    const collide = [treeEdge('a2a3', p), treeEdge('b2b3', p + 2 ** -40), treeEdge('c2c3', 1 - 2 * p - 2 ** -40)];
    expect(priorFlags(collide.map((e) => e.stats.prior))).toBe(2);
    expect(emulateKernelStep(collide, new Map(), CONSTANT, tables).ambiguous).toBe(true);
  });

  it('Lemma A on 20,000 random nodes: an unflagged pick is the oracle\'s, and T̂ ≥ 1.43 τ′ on every edge with n′ ≥ 1', () => {
    const rng = createRng(17);
    const big = PUCTS.map((p) => buildSelectionTables(p, 512));
    let ambiguous = 0;
    let unambiguous = 0;
    let minRatio = Infinity;
    for (let iter = 0; iter < 20_000; iter++) {
      const which = iter % PUCTS.length;
      const m = 2 + Math.floor(rng() * 12);
      // Integer prior weights (many exact ties) or real ones
      const weights = Array.from({ length: m }, () => (iter % 2 === 0 ? 1 + Math.floor(rng() * 8) : rng() + 1e-3));
      const total = weights.reduce((a, b) => a + b, 0);
      const edges = weights.map((w, i) => {
        const visits = Math.floor(rng() * 7);
        const totalValue = visits === 0 ? 0 : (Math.floor(rng() * (16 * visits + 1)) - 8 * visits) / 8;
        return treeEdge(ACTIONS[i]!, w / total, visits, Math.max(-visits, Math.min(visits, totalValue)));
      });
      const virtual = new Map<TreeEdge, number>();
      for (const e of edges) if (rng() < 0.25) virtual.set(e, 1 + Math.floor(rng() * 3));
      const options = PUCTS[which]!;
      const emu = emulateKernelStep(edges, virtual, options, big[which]!);
      const oracle = analyzeStep(edges, virtual, options, big[which]!);
      if (emu.ambiguous) ambiguous++;
      else {
        unambiguous++;
        expect(emu.pick, `iteration ${iter}`).toBe(oracle.oracle.index);
      }
      if (emu.n > 0) emu.edges.forEach((e, i) => (minRatio = Math.min(minRatio, e.bound / oracle.edges[i]!.tau)));
    }
    expect(ambiguous).toBeGreaterThan(0);
    expect(unambiguous).toBeGreaterThan(0);
    expect(minRatio).toBeGreaterThanOrEqual(1.43);
  });
});
