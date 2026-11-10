/**
 * F6: two move orders reach the same position, and the tree keeps them as separate nodes (D1, D2)
 *
 * A transposition table keyed by position would merge the depth-3 nodes, give 6 evaluator calls instead of 7, and mix their statistics
 * The depth-3 script entries give only a value, so they get uniform priors, which pass validation and are never read within 6 simulations
 */

import { describe, expect, it } from 'vitest';

import { ChessState, scorePuctEdges, validatePriorDistribution } from '../../src/index.js';
import { SerialMcts } from '../../src/mcts/index.js';
import { C1, F6_TABLE, F6_TRANSPOSED_FEN } from '../fixtures/mcts.js';
import { playAll } from '../helpers/assertions.js';
import { countExpanded, countingEvaluator, edgeAt, pathOf, scriptedEvaluator, simulateChecked } from '../helpers/mcts.js';

describe('F6 transpositions remain separate nodes', () => {
  it('evaluates and records both depth-3 nodes separately although their FENs are equal', async () => {
    const evaluator = countingEvaluator(scriptedEvaluator(F6_TABLE));
    const search = await SerialMcts.create(ChessState.initial(), evaluator, C1);

    // Root scores (b1c3, g1f3) before each simulation, from the specification's table
    const expectedScores = [
      [0, 0],
      [0.25, 0.5],
      [0.35355, 0.35355],
      [0.28868, 0.43301],
      [0.33333, 0.33333],
      [0.19618, 0.37268],
    ];
    const traces = [];
    for (const [i, [b1c3, g1f3]] of expectedScores.entries()) {
      const edges = search.rootStatistics().map(({ action, prior, visits, totalValue }) => ({ action, stats: { prior, visits, totalValue } }));
      const scores = scorePuctEdges(edges, C1.puct);
      expect(scores.find((s) => s.action === 'b1c3')!.score, `b1c3 before sim ${i + 1}`).toBeCloseTo(b1c3!, 5);
      expect(scores.find((s) => s.action === 'g1f3')!.score, `g1f3 before sim ${i + 1}`).toBeCloseTo(g1f3!, 5);
      traces.push(await simulateChecked(search));
    }
    expect(traces.map(pathOf)).toEqual(['b1c3', 'g1f3', 'b1c3 g8f6', 'g1f3 g8f6', 'b1c3 g8f6 g1f3', 'g1f3 g8f6 b1c3']);

    const view = search.describe();
    const queenKnightFirst = edgeAt(view, 'b1c3 g8f6 g1f3');
    const kingKnightFirst = edgeAt(view, 'g1f3 g8f6 b1c3');
    expect(queenKnightFirst.child!.fen).toBe(F6_TRANSPOSED_FEN);
    expect(kingKnightFirst.child!.fen).toBe(F6_TRANSPOSED_FEN);
    expect(queenKnightFirst.child!.history).toEqual(['b1c3', 'g8f6', 'g1f3']);
    expect(kingKnightFirst.child!.history).toEqual(['g1f3', 'g8f6', 'b1c3']);
    expect([queenKnightFirst.visits, queenKnightFirst.totalValue]).toEqual([1, -0.25]);
    expect([kingKnightFirst.visits, kingKnightFirst.totalValue]).toEqual([1, 0.25]);
    expect(edgeAt(view, 'b1c3')).toMatchObject({ visits: 3, totalValue: -0.25 });
    expect(edgeAt(view, 'g1f3')).toMatchObject({ visits: 3, totalValue: 0.25 });
    expect(evaluator.calls).toBe(7);
    expect(countExpanded(view)).toBe(7);
  });

  it('gives the value-only depth-3 entries a uniform prior distribution that passes Stage 1 validation', async () => {
    for (const path of ['b1c3 g8f6 g1f3', 'g1f3 g8f6 b1c3']) {
      const state = playAll(ChessState.initial(), path.split(' '));
      const [evaluation] = await scriptedEvaluator(F6_TABLE).evaluate([state]);
      const priors = state.legalMoveIds().map((move) => evaluation!.priors.get(move)!);
      expect(new Set(priors).size).toBe(1);
      expect(() => validatePriorDistribution(priors)).not.toThrow();
    }
  });
});
