/**
 * Root reports: statistics with q = null for unvisited edges, π at τ = 1, the greedy tie-break, and describe()
 */

import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { SerialMcts, type TreeView } from '../../src/mcts/index.js';
import { C1, F4_FEN, F5_TABLE, F6_TABLE } from '../fixtures/mcts.js';
import { edgeAt, runChecked, scriptedEvaluator } from '../helpers/mcts.js';

async function search(root: ChessState, evaluator = scriptedEvaluator(F5_TABLE), simulations = 0) {
  const result = await SerialMcts.create(root, evaluator, C1);
  await runChecked(result, simulations);
  return result;
}

function expectDeepFrozen(value: unknown): void {
  if (typeof value !== 'object' || value === null) return;
  expect(Object.isFrozen(value)).toBe(true);
  for (const child of Object.values(value)) expectDeepFrozen(child);
}

describe('rootStatistics', () => {
  it('reports Q = W/N for visited edges and null, never a number, for unvisited ones', async () => {
    const f5 = await search(ChessState.initial(), scriptedEvaluator(F5_TABLE), 5);
    const stats = f5.rootStatistics();
    expect(stats.find((edge) => edge.action === 'e2e4')).toEqual({ action: 'e2e4', prior: 0.75, visits: 2, totalValue: -0.5, q: -0.25 });
    expect(stats.find((edge) => edge.action === 'd2d4')).toEqual({ action: 'd2d4', prior: 0.25, visits: 3, totalValue: 1, q: 1 / 3 });
    const unvisited = stats.filter((edge) => edge.visits === 0);
    expect(unvisited).toHaveLength(18);
    expect(unvisited.every((edge) => edge.q === null && edge.totalValue === 0 && edge.prior === 0)).toBe(true);
    expectDeepFrozen(stats);
  });
});

describe('visitDistribution', () => {
  it('has every legal root move as a key, exactly 0 for unvisited moves, and sums to 1', async () => {
    const f5 = await search(ChessState.initial(), scriptedEvaluator(F5_TABLE), 5);
    const pi = f5.visitDistribution();
    expect([...pi.keys()]).toEqual(ChessState.initial().legalMoveIds());
    expect(pi.get('e2e4' as never)).toBe(0.4);
    expect(pi.get('d2d4' as never)).toBe(0.6);
    expect([...pi.values()].filter((p) => p === 0)).toHaveLength(18);
    expect([...pi.values()].reduce((sum, p) => sum + p, 0)).toBe(1);
  });
});

describe('greedyAction', () => {
  it('chooses the most visited move', async () => {
    expect((await search(ChessState.initial(), scriptedEvaluator(F5_TABLE), 5)).greedyAction()).toBe('d2d4');
  });

  it('breaks a visit tie by the larger prior', async () => {
    // After two F5 simulations, e2e4 and d2d4 each have N = 1, with priors 0.75 and 0.25
    const f5 = await search(ChessState.initial(), scriptedEvaluator(F5_TABLE), 2);
    expect(f5.rootStatistics().filter((edge) => edge.visits === 1).map((edge) => edge.action)).toEqual(['d2d4', 'e2e4']);
    expect(f5.greedyAction()).toBe('e2e4');
  });

  it('breaks a visit and prior tie by the smaller MoveId, independent of edge order', async () => {
    // After six F6 simulations, b1c3 and g1f3 each have N = 3 and P = 0.5
    const f6 = await search(ChessState.initial(), scriptedEvaluator(F6_TABLE), 6);
    expect(f6.greedyAction()).toBe('b1c3');
    // After 20 uniform simulations every root move has N = 1 and P = 1/20
    const uniform = await search(ChessState.initial(), new UniformEvaluator(), 20);
    expect(uniform.greedyAction()).toBe('a2a3');
  });
});

describe('describe', () => {
  it('is deep-frozen plain data that survives structured cloning', async () => {
    const f5 = await search(ChessState.initial(), scriptedEvaluator(F5_TABLE), 5);
    const view = f5.describe();
    expectDeepFrozen(view);
    expect(structuredClone(view)).toEqual(view);
    expect(JSON.parse(JSON.stringify(view))).toEqual(view);
    expect(f5.describe()).not.toBe(view);
    expect(f5.describe()).toEqual(view);
  });

  it('reports a terminal child with its exact value, no WDL, and no edges', async () => {
    const f4 = await search(ChessState.fromFen(F4_FEN), scriptedEvaluator({ '': { priors: { f1f7: 0.5, f1f8: 0.5 }, value: 0 } }), 2);
    const view: TreeView = f4.describe();
    expect(edgeAt(view, 'f1f7').child).toEqual({
      history: ['f1f7'],
      fen: ChessState.fromFen(F4_FEN).play('f1f7').fen(),
      kind: 'terminal',
      value: { value: 0, player: 'b' },
      wdl: null,
      edges: [],
    });
    expect(edgeAt(view, 'f1f8').child).toMatchObject({ kind: 'terminal', value: { value: -1, player: 'b' }, wdl: null });
  });
});
