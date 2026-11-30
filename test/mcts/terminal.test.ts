/**
 * Terminal leaves are scored by the rules and never evaluated
 *
 * F2: fifty-move draws, checkmate precedence on the 100th half-move, and reuse of cached terminal values
 * F3: threefold repetition depends on the history, including the history before the root, not on the FEN
 * F4: stalemate and checkmate among siblings
 */

import { describe, expect, it } from 'vitest';

import { ChessState, scorePuctEdges } from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { SerialMcts } from '../../src/mcts/index.js';
import { C1, F2_FEN, F3_MOVES, F4_FEN } from '../fixtures/mcts.js';
import { playAll } from '../helpers/assertions.js';
import { countExpanded, countingEvaluator, edgeAt, pathOf, runChecked, scriptedEvaluator, simulateChecked } from '../helpers/mcts.js';

describe('F2 fifty-move rule, checkmate precedence, and terminal revisits', () => {
  it('scores 49 of 50 simulations from the rules and calls the evaluator only for the root', async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    const root = ChessState.fromFen(F2_FEN);
    expect(root.legalMoveIds()).toHaveLength(20);
    const search = await SerialMcts.create(root, evaluator, C1);

    const firstSeven = await runChecked(search, 7);
    expect(firstSeven.slice(0, 6).map(pathOf)).toEqual(['a1a2', 'a1a3', 'a1a4', 'a1a5', 'a1a6', 'a1a7']);
    for (const trace of firstSeven.slice(0, 6)) {
      expect(trace.kind).toBe('terminal-new');
      expect(trace.leafValue).toEqual({ value: 0, player: 'b' });
    }
    expect(firstSeven[6]).toEqual({ path: ['a1a8'], kind: 'terminal-new', leafValue: { value: -1, player: 'b' } });
    expect(edgeAt(search.describe(), 'a1a8')).toMatchObject({ visits: 1, totalValue: 1 });
    for (const move of ['a1a2', 'a1a3', 'a1a4', 'a1a5', 'a1a6', 'a1a7']) {
      const edge = edgeAt(search.describe(), move);
      expect([edge.visits, Object.is(edge.totalValue, 0)]).toEqual([1, true]);
      expect(edge.child!.kind).toBe('terminal');
    }

    const next = await runChecked(search, 42);
    // Sim 50, with n = 49 and N(a1a8) = 43: a1a8 scores 1 + 0.05·7/44 ≈ 1.00795 against 0.05·7 = 0.35 for an unvisited edge
    const edges = search.rootStatistics().map(({ action, prior, visits, totalValue }) => ({ action, stats: { prior, visits, totalValue } }));
    const scores = scorePuctEdges(edges, C1.puct);
    expect(scores.find((s) => s.action === 'a1a8')!.score).toBeCloseTo(1.00795, 5);
    expect(scores.find((s) => s.action === 'a1b1')!.score).toBeCloseTo(0.35, 10);
    const last = await simulateChecked(search);

    for (const trace of [...next, last]) {
      expect(trace).toEqual({ path: ['a1a8'], kind: 'terminal-revisit', leafValue: { value: -1, player: 'b' } });
    }
    const a1a8 = search.rootStatistics().find((edge) => edge.action === 'a1a8')!;
    expect(a1a8).toMatchObject({ visits: 44, totalValue: 44, q: 1 });
    const unvisited = search.rootStatistics().filter((edge) => edge.visits === 0);
    expect(unvisited).toHaveLength(13);
    expect(unvisited.every((edge) => edge.q === null)).toBe(true);
    expect(evaluator.calls).toBe(1);
    expect(countExpanded(search.describe())).toBe(1);
    expect(search.greedyAction()).toBe('a1a8');
    expect(search.visitDistribution().get('a1a8' as never)).toBe(44 / 50);
  });
});

describe('F3 threefold repetition depends on history, not FEN', () => {
  const rootA = playAll(ChessState.initial(), F3_MOVES);
  // Root priors put all mass on f6g8; every other state gets uniform priors and value 0.5, keyed by FEN so all roots match
  const table = { [rootA.fen()]: { priors: { f6g8: 1 }, value: 0.5 } };

  async function firstSimulation(root: ChessState) {
    const evaluator = countingEvaluator(scriptedEvaluator(table, { fallbackValue: 0.5, key: (state) => state.fen() }));
    const search = await SerialMcts.create(root, evaluator, C1);
    expect(evaluator.calls).toBe(1);
    const trace = await simulateChecked(search);
    return { search, evaluator, trace };
  }

  it('has the expected fixture facts', () => {
    expect(rootA.ply).toBe(7);
    expect(rootA.sideToMove).toBe('b');
    expect(rootA.legalMoveIds()).toHaveLength(22);
    expect(rootA.play('f6g8').status()).toMatchObject({ kind: 'draw', reasons: expect.arrayContaining(['threefold-repetition']) });
    expect(ChessState.fromFen(rootA.fen()).play('f6g8').status().kind).toBe('ongoing');
  });

  for (const [label, makeRoot] of [
    ['root A, built by play', () => rootA],
    ["root A', rebuilt from its snapshot", () => ChessState.fromSnapshot(rootA.snapshot())],
  ] as const) {
    it(`${label}: f6g8 is a terminal threefold draw and is not evaluated`, async () => {
      const { search, evaluator, trace } = await firstSimulation(makeRoot());
      expect(trace).toEqual({ path: ['f6g8'], kind: 'terminal-new', leafValue: { value: 0, player: 'w' } });
      const edge = edgeAt(search.describe(), 'f6g8');
      expect([edge.visits, Object.is(edge.totalValue, 0)]).toEqual([1, true]);
      expect(evaluator.calls).toBe(1);
    });
  }

  it('root B, the same FEN without history: f6g8 is ongoing and is evaluated', async () => {
    const { search, evaluator, trace } = await firstSimulation(ChessState.fromFen(rootA.fen()));
    expect(trace).toEqual({ path: ['f6g8'], kind: 'expanded', leafValue: { value: 0.5, player: 'w' } });
    expect(edgeAt(search.describe(), 'f6g8')).toMatchObject({ visits: 1, totalValue: -0.5 });
    expect(evaluator.calls).toBe(2);
  });
});

describe('F4 stalemate versus mate among siblings', () => {
  it('scores the stalemate 0 and the mate +1 for the mover, with one evaluator call', async () => {
    const evaluator = countingEvaluator(scriptedEvaluator({ '': { priors: { f1f7: 0.5, f1f8: 0.5 }, value: 0 } }));
    const root = ChessState.fromFen(F4_FEN);
    expect(root.legalMoveIds()).toHaveLength(27);
    expect(root.play('f1f7').status().kind).toBe('draw');
    expect(root.play('f1c4').status().kind).toBe('draw');
    expect(root.play('f1f8').status()).toEqual({ kind: 'checkmate', winner: 'w' });
    const search = await SerialMcts.create(root, evaluator, C1);

    const scoreOf = (move: string) => {
      const edges = search.rootStatistics().map(({ action, prior, visits, totalValue }) => ({ action, stats: { prior, visits, totalValue } }));
      return scorePuctEdges(edges, C1.puct).find((s) => s.action === move)!.score;
    };

    const sim1 = await simulateChecked(search);
    expect(sim1).toEqual({ path: ['f1f7'], kind: 'terminal-new', leafValue: { value: 0, player: 'b' } });
    expect([scoreOf('f1f7'), scoreOf('f1f8')]).toEqual([0.25, 0.5]);
    const sim2 = await simulateChecked(search);
    expect(sim2).toEqual({ path: ['f1f8'], kind: 'terminal-new', leafValue: { value: -1, player: 'b' } });
    expect(scoreOf('f1f7')).toBeCloseTo(0.35355, 5);
    expect(scoreOf('f1f8')).toBeCloseTo(1.35355, 5);
    const sim3 = await simulateChecked(search);
    expect(sim3).toEqual({ path: ['f1f8'], kind: 'terminal-revisit', leafValue: { value: -1, player: 'b' } });

    expect(edgeAt(search.describe(), 'f1f7')).toMatchObject({ visits: 1, totalValue: 0 });
    expect(edgeAt(search.describe(), 'f1f8')).toMatchObject({ visits: 2, totalValue: 2 });
    expect(evaluator.calls).toBe(1);
  });
});
