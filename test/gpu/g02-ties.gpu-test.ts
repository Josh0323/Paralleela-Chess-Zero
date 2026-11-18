/**
 * G2 and G2b (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): tie-breaking and canonical move order on real hardware
 *
 * Each case lists its predicted class, and its near-tie reason where the case is built to be one; for near-ties whose f32 outcome is
 * certain, the GPU's pick is also asserted. G2b: when every score and prior ties, the GPU picks the compareMoveIds minimum
 * Negative controls: M3 (lower prior wins) and M4 (larger key wins) must each produce at least one FAIL
 */

import { afterAll, describe, expect, it } from 'vitest';

import { compareMoveIds, createRng, type MoveId, type PuctOptions } from '../../src/index.js';
import { serializeTree, type IndexedTree } from '../../src/gpu/snapshot.js';
import { EquivalenceStats, type Reason } from '../helpers/equivalence.js';
import { edgeOf, expanded, randomPositions } from '../helpers/gpu.js';
import type { EdgeSpec } from '../helpers/gpu-select-fixtures.js';
import { ADAPTER, compareRun, expectNoFailures, mutantSelector, run, useGpu, writeReport, type MutantName } from './harness.js';

const gpu = useGpu();
const stats = new EquivalenceStats();
const outcomes: { name: string; classification: string; oracle: number; gpu: number; reasons: readonly string[] }[] = [];
afterAll(() => writeReport('g02', { stats: stats.toJSON(), outcomes }));

const C1: PuctOptions = { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 };
const treeOf = (edges: readonly EdgeSpec[]) => serializeTree(expanded(edges.map(([a, p, n, w]) => edgeOf(a, p, n, w))));

interface TieCase {
  readonly name: string;
  readonly edges: readonly EdgeSpec[];
  readonly predicted: 'EXACT' | 'NEAR_TIE';
  readonly reason?: Reason;
  /** The local index f32 arithmetic must choose, where that is certain */
  readonly gpuPick?: number;
}

const CASES: readonly TieCase[] = [
  { name: 'n = 0, distinct priors: the largest prior', edges: [['a2a3', 0.1, 0, 0], ['e2e4', 0.6, 0, 0], ['d2d4', 0.3, 0, 0]], predicted: 'EXACT' },
  { name: 'n = 0, equal priors: the smaller key', edges: [['h2h3', 0.5, 0, 0], ['a2a3', 0.5, 0, 0]], predicted: 'EXACT' },
  { name: 'identical f32 inputs, visited: the smaller key', edges: [['b2b3', 0.4, 2, 1], ['a2a3', 0.4, 2, 1], ['c2c3', 0.2, 0, 0]], predicted: 'EXACT' },
  {
    name: 'promotion keys at n = 0: a7a8 sorts before every promotion',
    edges: [['a7a8r', 0.2, 0, 0], ['a7a8q', 0.2, 0, 0], ['a7a8', 0.2, 0, 0], ['a7a8n', 0.2, 0, 0], ['a7a8b', 0.2, 0, 0]],
    predicted: 'EXACT',
  },
  { name: 'promotion keys only: b before n, q, r', edges: [['a7a8r', 0.25, 0, 0], ['a7a8q', 0.25, 0, 0], ['a7a8n', 0.25, 0, 0], ['a7a8b', 0.25, 0, 0]], predicted: 'EXACT' },
  {
    name: 'priors equal only in f32: the CPU takes the larger f64 prior, f32 falls back to the key',
    edges: [['h2h3', 0.5 + 1e-12, 0, 0], ['a2a3', 0.5 - 1e-12, 0, 0]],
    predicted: 'NEAR_TIE',
    reason: 'PRIOR_F32_COLLISION',
    gpuPick: 1,
  },
  {
    name: 'subnormal priors on otherwise tied visited edges',
    edges: [['a2a3', 1e-40, 1, 0.5], ['b2b3', 2e-40, 1, 0.5], ['c2c3', 1 - 3e-40, 1, -1]],
    predicted: 'NEAR_TIE',
    reason: 'SUBNORMAL_PRIOR',
  },
  { name: 'totals one f64 ulp apart round to the same f32', edges: [['a2a3', 0.5, 1, 0.5], ['b2b3', 0.5, 1, 0.5 + 2 ** -53]], predicted: 'NEAR_TIE', reason: 'SCORE_WITHIN_TAU', gpuPick: 0 },
  { name: 'exact f64 score tie with different inputs', edges: [['a2a4', 0.25, 0, 0], ['b2b4', 0.75, 2, 0], ['c2c4', 0, 2, -2]], predicted: 'NEAR_TIE', reason: 'SCORE_WITHIN_TAU' },
];

describe(`G2 tie-breaking on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it.each(CASES)('$name', async (tie) => {
    const tree = treeOf(tie.edges);
    const local = new EquivalenceStats();
    const [c] = compareRun(tree, await run(gpu.ctx(), tree, C1, { nodes: [0], diagnostics: true }), local);
    stats.add(c!);
    outcomes.push({ name: tie.name, classification: c!.classification, oracle: c!.oracleIndex, gpu: c!.gpuIndex, reasons: c!.reasons });
    expectNoFailures(local, tie.name);
    expect(c!.classification).toBe(tie.predicted);
    if (tie.predicted === 'EXACT') expect(c!.gpuIndex).toBe(c!.oracleIndex);
    if (tie.reason !== undefined) expect(c!.reasons).toContain(tie.reason);
    if (tie.gpuPick !== undefined) expect(c!.gpuIndex).toBe(tie.gpuPick);
  });

  it('G2b: with every score and prior tied, picks the compareMoveIds minimum of 200 random real MoveId subsets', async () => {
    const rng = createRng(4242);
    const pool = randomPositions(99, 8, 40).flatMap((state) => [...state.legalMoveIds()]);
    const unique = [...new Set(pool)];
    const trees: { tree: IndexedTree; min: MoveId; moves: MoveId[] }[] = [];
    for (let t = 0; t < 200; t++) {
      const k = 2 + Math.floor(rng() * 30);
      const chosen = new Set<MoveId>();
      while (chosen.size < Math.min(k, unique.length)) chosen.add(unique[Math.floor(rng() * unique.length)]!);
      const moves = [...chosen];
      // Equal priors 1/k: every n = 0 score is 0 and every prior ties, so only the key decides
      trees.push({ tree: treeOf(moves.map((m) => [m, 1 / moves.length, 0, 0] as const)), min: [...moves].sort(compareMoveIds)[0]!, moves });
    }
    const before = stats.counts.FAIL;
    for (const { tree, min, moves } of trees) {
      const result = await run(gpu.ctx(), tree, C1, { nodes: [0] });
      const [c] = compareRun(tree, result, stats);
      expect(c!.classification).toBe('EXACT');
      expect(moves[result.batch.results[0]!.localIndex]).toBe(min);
    }
    expect(stats.counts.FAIL).toBe(before);
  });

  it.each([
    ['M3', 0],
    ['M4', 1],
  ] as [MutantName, number][])('negative control %s produces at least one FAIL', async (m, caseIndex) => {
    const selector = await mutantSelector(gpu.ctx().device, m);
    const local = new EquivalenceStats();
    const tree = treeOf(CASES[caseIndex]!.edges);
    compareRun(tree, await run(gpu.ctx(), tree, C1, { nodes: [0], selector }), local);
    selector.dispose();
    expect(local.counts.FAIL, `${m} must be detected`).toBeGreaterThan(0);
  });
});
