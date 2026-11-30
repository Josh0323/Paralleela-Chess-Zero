/**
 * Simulations on expanded trees: first visits (F1) and the multi-ply hand trace with alternating signs (F5)
 *
 * Every simulation goes through simulateChecked, which runs assertTreeInvariants (I1–I8, I13),
 * checks that priors never change (I7) and that exactly the traced edges gained a visit (I10)
 * Hand-derived root scores are cross-checked with scorePuctEdges before each simulation
 */

import { describe, expect, it } from 'vitest';

import { ChessState, scorePuctEdges } from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { SerialMcts, type TreeView } from '../../src/mcts/index.js';
import { C1, F5_TABLE, F5_WDL_TABLE } from '../fixtures/mcts.js';
import { countExpanded, countingEvaluator, edgeAt, pathOf, runChecked, scriptedEvaluator, simulateChecked } from '../helpers/mcts.js';

/** PUCT scores of the named root moves, from scorePuctEdges, for comparison with hand-derived tables */
function rootScores(search: SerialMcts, ...moves: string[]): number[] {
  const edges = search.rootStatistics().map(({ action, prior, visits, totalValue }) => ({ action, stats: { prior, visits, totalValue } }));
  const scores = scorePuctEdges(edges, C1.puct);
  return moves.map((move) => scores.find((score) => score.action === move)!.score);
}

const stats = (view: TreeView, path: string) => {
  const { visits, totalValue } = edgeAt(view, path);
  return [visits, totalValue];
};

describe('F1 first simulations from the initial position', () => {
  it('visits every root move once, in legalMoveIds() order, with the root evaluation outside the count', async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    const root = ChessState.initial();
    const search = await SerialMcts.create(root, evaluator, C1);

    const first = await simulateChecked(search);
    expect(first).toEqual({ path: ['a2a3'], kind: 'expanded', leafValue: { value: 0, player: 'b' } });
    expect(evaluator.calls).toBe(2);
    const a2a3 = search.rootStatistics()[0]!;
    expect([a2a3.action, a2a3.visits, a2a3.q]).toEqual(['a2a3', 1, 0]);
    expect(Object.is(a2a3.totalValue, 0)).toBe(true);

    // Sim 2: U(a2a3) = 0.05·1/2 = 0.025 against U(unvisited) = 0.05
    expect(rootScores(search, 'a2a3', 'a2a4')).toEqual([0.025, 0.05]);
    const second = await simulateChecked(search);
    expect(second.path).toEqual(['a2a4']);

    const rest = await runChecked(search, 18);
    expect([first, second, ...rest].map((trace) => trace.path[0])).toEqual(root.legalMoveIds());
    expect(search.rootStatistics().every((edge) => edge.visits === 1)).toBe(true);
    expect(search.simulations).toBe(20);
    expect(evaluator.calls).toBe(21);
    expect(countExpanded(search.describe())).toBe(21);
    expect(evaluator.batchSizes.every((size) => size === 1)).toBe(true);
  });
});

describe('F5 multi-ply backup with alternating signs', () => {
  // Root scores (e2e4, d2d4) before each simulation, from the specification's table
  const expectedScores = [
    [0, 0],
    [0.125, 0.25],
    [0.28033, 0.67678],
    [0.39952, 0.45684],
    [0.5, 0.45833],
  ];

  async function runF5(table = F5_TABLE) {
    const evaluator = countingEvaluator(scriptedEvaluator(table));
    const search = await SerialMcts.create(ChessState.initial(), evaluator, C1);
    const traces = [];
    const views = [];
    for (const [i, [e2e4, d2d4]] of expectedScores.entries()) {
      const [scoreE, scoreD] = rootScores(search, 'e2e4', 'd2d4');
      expect(scoreE, `e2e4 score before sim ${i + 1}`).toBeCloseTo(e2e4!, 5);
      expect(scoreD, `d2d4 score before sim ${i + 1}`).toBeCloseTo(d2d4!, 5);
      traces.push(await simulateChecked(search));
      views.push(search.describe());
    }
    return { search, evaluator, traces, views };
  }

  it('follows the hand trace exactly, including leaf values and every (N, W) update', async () => {
    const { search, evaluator, traces, views } = await runF5();
    expect(traces.map(pathOf)).toEqual(['e2e4', 'd2d4', 'd2d4 d7d5', 'd2d4 d7d5 c2c4', 'e2e4 e7e5']);
    expect(traces.map((trace) => trace.kind)).toEqual(['expanded', 'expanded', 'expanded', 'expanded', 'expanded']);
    expect(traces.map((trace) => trace.leafValue)).toEqual([
      { value: 0.25, player: 'b' },
      { value: -0.5, player: 'b' },
      { value: 0.125, player: 'w' },
      { value: -0.375, player: 'b' },
      { value: -0.25, player: 'w' },
    ]);

    expect(stats(views[0]!, 'e2e4')).toEqual([1, -0.25]);
    expect(stats(views[1]!, 'd2d4')).toEqual([1, 0.5]);
    expect(stats(views[2]!, 'd2d4')).toEqual([2, 0.625]);
    expect(stats(views[2]!, 'd2d4 d7d5')).toEqual([1, -0.125]);
    expect(stats(views[3]!, 'd2d4')).toEqual([3, 1]);
    expect(stats(views[3]!, 'd2d4 d7d5')).toEqual([2, -0.5]);
    expect(stats(views[3]!, 'd2d4 d7d5 c2c4')).toEqual([1, 0.375]);
    expect(stats(views[4]!, 'e2e4')).toEqual([2, -0.5]);
    expect(stats(views[4]!, 'e2e4 e7e5')).toEqual([1, 0.25]);

    // Final checks: n(root) = 2 + 3, I4 and I6 at d2d4 and d2d4 d7d5, six evaluator calls
    const final = views[4]!;
    expect(search.simulations).toBe(5);
    expect(final.edges.reduce((sum, edge) => sum + edge.visits, 0)).toBe(5);
    expect(stats(final, 'd2d4')).toEqual([3, 1]);
    expect(stats(final, 'd2d4 d7d5')).toEqual([2, -0.5]);
    expect(evaluator.calls).toBe(6);
    expect(countExpanded(final)).toBe(6);
    expect(search.greedyAction()).toBe('d2d4');
  });

  it('gives identical traces and statistics when d2d4 reports w − l = −0.5 with nonzero draw mass', async () => {
    const plain = await runF5(F5_TABLE);
    const variant = await runF5(F5_WDL_TABLE);
    expect(variant.traces).toEqual(plain.traces);
    // Only the stored WDL of the d2d4 node may differ
    const withoutWdl = (view: TreeView): unknown => ({ ...view, wdl: null, edges: view.edges.map((edge) => ({ ...edge, child: edge.child && withoutWdl(edge.child) })) });
    expect(withoutWdl(variant.views[4]!)).toEqual(withoutWdl(plain.views[4]!));
    expect(edgeAt(variant.views[4]!, 'd2d4').child!.wdl).toEqual({ w: 0.125, d: 0.25, l: 0.625 });
    expect(edgeAt(variant.views[4]!, 'd2d4').child!.value).toEqual({ value: -0.5, player: 'b' });
  });

  it('stores the WDL for the side to move and backs it up with the opposite sign to the parent', async () => {
    const { views } = await runF5();
    const d2d4 = edgeAt(views[1]!, 'd2d4');
    expect(d2d4.child).toMatchObject({ kind: 'expanded', wdl: { w: 0.25, d: 0, l: 0.75 }, value: { value: -0.5, player: 'b' } });
    expect(d2d4.totalValue).toBe(0.5);
  });
});
