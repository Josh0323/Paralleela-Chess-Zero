/**
 * Search creation: root evaluation outside the simulation count, terminal roots, and option validation
 * Fixtures F1 (creation) and F4 (terminal roots)
 */

import { describe, expect, it } from 'vitest';

import { ChessState, type Evaluator } from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { SerialMcts, assertTreeInvariants, type MctsOptions } from '../../src/mcts/index.js';
import { C1, F4_STALEMATE_ROOT_FEN, FOOLS_MATE } from '../fixtures/mcts.js';
import { playAll } from '../helpers/assertions.js';
import { countingEvaluator, expectCode, expectMctsError, simulateChecked } from '../helpers/mcts.js';

describe('F1 creation', () => {
  it('evaluates the root once and creates one unvisited edge per legal move, in legalMoveIds() order', async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    const root = ChessState.initial();
    const search = await SerialMcts.create(root, evaluator, C1);
    assertTreeInvariants(search);

    expect(evaluator.calls).toBe(1);
    expect(search.simulations).toBe(0);
    const stats = search.rootStatistics();
    expect(stats.map((edge) => edge.action)).toEqual(root.legalMoveIds());
    expect(stats).toHaveLength(20);
    for (const edge of stats) {
      expect(edge).toEqual({ action: edge.action, prior: 1 / 20, visits: 0, totalValue: 0, q: null });
    }
    expect(search.rootWdl()).toEqual({ w: 0.5, d: 0, l: 0.5 });
    expect(search.rootValue()).toEqual({ value: 0, player: 'w' });
    expect(search.rootStatus).toEqual({ kind: 'ongoing' });
    expect(search.rootState).toBe(root);
    await expectMctsError(Promise.resolve().then(() => search.greedyAction()), 'no-visits');
    await expectMctsError(Promise.resolve().then(() => search.visitDistribution()), 'no-visits');
  });
});

describe('F4 terminal roots', () => {
  it('accepts a stalemated root without calling the evaluator and rejects every simulation and move choice', async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    const search = await SerialMcts.create(ChessState.fromFen(F4_STALEMATE_ROOT_FEN), evaluator, C1);
    assertTreeInvariants(search);

    expect(evaluator.calls).toBe(0);
    expect(search.rootStatus.kind).toBe('draw');
    expect(search.rootValue()).toEqual({ value: 0, player: 'b' });
    expect(search.rootWdl()).toBeNull();
    expect(search.simulations).toBe(0);
    expect(search.rootStatistics()).toEqual([]);
    expect(search.describe()).toMatchObject({ kind: 'terminal', wdl: null, edges: [] });
    await expectMctsError(search.runSimulation(), 'terminal-root');
    await expectMctsError(search.runSimulations(1), 'terminal-root');
    await expect(search.runSimulations(0)).resolves.toBeUndefined();
    await expectMctsError(Promise.resolve().then(() => search.greedyAction()), 'terminal-root');
    await expectMctsError(Promise.resolve().then(() => search.visitDistribution()), 'terminal-root');
    expect(search.simulations).toBe(0);
    expect(evaluator.calls).toBe(0);
    assertTreeInvariants(search);
  });

  it("scores fool's mate at the root as −1 for the checkmated side to move", async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    const search = await SerialMcts.create(playAll(ChessState.initial(), FOOLS_MATE), evaluator, C1);
    expect(evaluator.calls).toBe(0);
    expect(search.rootStatus).toEqual({ kind: 'checkmate', winner: 'b' });
    expect(search.rootValue()).toEqual({ value: -1, player: 'w' });
    await expectMctsError(search.runSimulation(), 'terminal-root');
  });
});

describe('option validation', () => {
  const root = ChessState.initial();

  it('rejects a root that is not a ChessState, an evaluator without evaluate, and malformed options', async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    await expectMctsError(SerialMcts.create(root.snapshot() as unknown as ChessState, evaluator, C1), 'invalid-options');
    await expectMctsError(SerialMcts.create(root, {} as Evaluator, C1), 'invalid-options');
    await expectMctsError(SerialMcts.create(root, null as unknown as Evaluator, C1), 'invalid-options');
    await expectMctsError(SerialMcts.create(root, evaluator, null as unknown as MctsOptions), 'invalid-options');
    await expectMctsError(SerialMcts.create(root, evaluator, {} as MctsOptions), 'invalid-options');
    expect(evaluator.calls).toBe(0);
  });

  it('propagates Stage 1 codes for a malformed schedule or unvisitedValue before calling the evaluator', async () => {
    const evaluator = countingEvaluator(new UniformEvaluator());
    const with_ = (puct: unknown) => SerialMcts.create(root, evaluator, { puct } as MctsOptions);
    await expectCode(with_({ exploration: { kind: 'constant', cPuct: -1 }, unvisitedValue: 0 }), 'invalid-exploration');
    await expectCode(with_({ exploration: { kind: 'constant', cPuct: Number.NaN }, unvisitedValue: 0 }), 'invalid-number');
    await expectCode(with_({ exploration: { kind: 'other' }, unvisitedValue: 0 }), 'invalid-exploration');
    await expectCode(with_({ exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 2 }), 'invalid-value');
    await expectCode(with_({ exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: Number.NaN }), 'invalid-number');
    expect(evaluator.calls).toBe(0);
  });

  it('copies and freezes the options, so later changes by the caller have no effect', async () => {
    const options = { puct: { exploration: { kind: 'constant' as const, cPuct: 1 }, unvisitedValue: 0 } };
    const evaluator = countingEvaluator(new UniformEvaluator());
    const search = await SerialMcts.create(root, evaluator, options);
    (options.puct.exploration as { cPuct: number }).cPuct = -1;
    await simulateChecked(search);
    expect(search.simulations).toBe(1);
  });
});
