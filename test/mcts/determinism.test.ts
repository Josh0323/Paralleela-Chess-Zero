/**
 * F8: determinism and isolation (I11)
 *
 * Identical inputs give identical trees and traces, regardless of how long each evaluation takes to resolve
 * The search never changes the root state it was given or the caller's evaluator tables
 */

import { describe, expect, it } from 'vitest';

import { ChessState, type Evaluator } from '../../src/index.js';
import { SerialMcts } from '../../src/mcts/index.js';
import { C1, F2_FEN, F3_MOVES, F5_TABLE } from '../fixtures/mcts.js';
import { playAll } from '../helpers/assertions.js';
import { pathOf, runChecked, scriptedEvaluator } from '../helpers/mcts.js';

/** Defers each result by a chain of 0 to 3 macrotask ticks, chosen by call index */
function delayedEvaluator(inner: Evaluator): Evaluator {
  let calls = 0;
  return {
    async evaluate(states) {
      const ticks = calls++ % 4;
      for (let i = 0; i < ticks; i++) await new Promise((resolve) => setTimeout(resolve, 0));
      return inner.evaluate(states);
    },
    async dispose() {},
  };
}

async function runF5(evaluator: Evaluator, root = ChessState.initial()) {
  const search = await SerialMcts.create(root, evaluator, C1);
  const traces = await runChecked(search, 5);
  return { view: search.describe(), traces: traces.map(pathOf) };
}

describe('F8 determinism and isolation', () => {
  it('gives deep-equal trees and identical traces for two runs with identical inputs', async () => {
    const first = await runF5(scriptedEvaluator(F5_TABLE));
    const second = await runF5(scriptedEvaluator(F5_TABLE));
    expect(second).toEqual(first);
  });

  it('gives the same tree when evaluations resolve after varying numbers of macrotask ticks', async () => {
    const immediate = await runF5(scriptedEvaluator(F5_TABLE));
    const delayed = await runF5(delayedEvaluator(scriptedEvaluator(F5_TABLE)));
    expect(delayed).toEqual(immediate);
  });

  it('leaves the root state unchanged', async () => {
    for (const root of [ChessState.initial(), playAll(ChessState.initial(), F3_MOVES), ChessState.fromFen(F2_FEN)]) {
      const history = [...root.history()];
      const fen = root.fen();
      // Uniform priors fit every root; the F5 table would give the F2 root no legal-move mass, which the search rightly rejects
      const search = await SerialMcts.create(root, scriptedEvaluator({}), C1);
      await runChecked(search, 5);
      expect(search.rootState).toBe(root);
      expect(root.history()).toEqual(history);
      expect(root.fen()).toBe(fen);
    }
  });

  it("does not mutate the caller's evaluator tables", async () => {
    // F5_TABLE is deep-frozen, so any write would also throw in strict mode
    const before = JSON.stringify(F5_TABLE);
    await runF5(scriptedEvaluator(F5_TABLE));
    expect(JSON.stringify(F5_TABLE)).toBe(before);
    expect(Object.isFrozen(F5_TABLE['d2d4'])).toBe(true);
  });
});
