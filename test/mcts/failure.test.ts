/**
 * F7: atomic failure, the evaluator contract, reentrancy, and simulation budgets
 *
 * A failing simulation must leave describe() and the simulation count exactly as they were,
 * and the next simulation must then behave as if the failure never happened
 * The failure after a successful evaluation, in the backup, is tested separately in backup-failure.test.ts
 */

import { describe, expect, it, vi } from 'vitest';

import { ChessState, type Evaluator } from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { MctsError, SerialMcts, assertTreeInvariants } from '../../src/mcts/index.js';
import { C1, F5_TABLE } from '../fixtures/mcts.js';
import {
  FAULTS,
  countingEvaluator,
  expectCode,
  expectMctsError,
  faultyEvaluator,
  invariantCheckingEvaluator,
  pathOf,
  runChecked,
  scriptedEvaluator,
  simulateChecked,
  throwingEvaluator,
} from '../helpers/mcts.js';

/** An evaluator whose behavior a test can switch between calls, passing a synchronous throw through unchanged */
function switchable(initial: Evaluator) {
  const handle = {
    current: initial,
    evaluate: (states: Parameters<Evaluator['evaluate']>[0]) => handle.current.evaluate(states),
    dispose: async () => {},
  };
  return handle;
}

/** F5 after 3 simulations; the uninterrupted 4th simulation expands d2d4 d7d5 c2c4 */
async function f5AfterThree() {
  const good = scriptedEvaluator(F5_TABLE);
  const evaluator = switchable(good);
  const search = await SerialMcts.create(ChessState.initial(), evaluator, C1);
  await runChecked(search, 3);
  return { good, evaluator, search };
}

const UNINTERRUPTED_FOURTH = 'd2d4 d7d5 c2c4';

describe('F7 a failing evaluation leaves the tree unchanged', () => {
  for (const { kind, code } of FAULTS) {
    it(`${kind} rejects with ${code}, changes nothing, and the next simulation recovers`, async () => {
      const { good, evaluator, search } = await f5AfterThree();
      const before = search.describe();

      evaluator.current = faultyEvaluator(good, kind);
      await expectCode(search.runSimulation(), code);
      expect(search.describe()).toEqual(before);
      expect(search.simulations).toBe(3);
      assertTreeInvariants(search);

      evaluator.current = good;
      expect(pathOf(await simulateChecked(search))).toBe(UNINTERRUPTED_FOURTH);
    });
  }

  for (const mode of ['sync', 'async'] as const) {
    it(`an evaluator that throws ${mode === 'sync' ? 'synchronously' : 'by rejecting'} gives evaluator-failed with the cause attached`, async () => {
      const { good, evaluator, search } = await f5AfterThree();
      const before = search.describe();
      const cause = new Error(`network unavailable (${mode})`);

      evaluator.current = throwingEvaluator(good, 0, cause, mode);
      const error = await expectMctsError(search.runSimulation(), 'evaluator-failed');
      expect(error.cause).toBe(cause);
      expect(error.message).toContain(cause.message);
      expect(search.describe()).toEqual(before);
      expect(search.simulations).toBe(3);

      evaluator.current = good;
      expect(pathOf(await simulateChecked(search))).toBe(UNINTERRUPTED_FOURTH);
    });
  }
});

describe('F7 a failing root evaluation creates no search', () => {
  for (const { kind, code } of FAULTS) {
    it(`${kind} at the root rejects create with ${code}`, async () => {
      await expectCode(SerialMcts.create(ChessState.initial(), faultyEvaluator(scriptedEvaluator(F5_TABLE), kind), C1), code);
    });
  }

  it('a throwing root evaluator rejects create with evaluator-failed', async () => {
    const cause = new Error('model not loaded');
    const error = await expectMctsError(
      SerialMcts.create(ChessState.initial(), throwingEvaluator(new UniformEvaluator(), 0, cause, 'sync'), C1),
      'evaluator-failed',
    );
    expect(error.cause).toBe(cause);
  });
});

describe('F7 a successful commit', () => {
  it('returns a frozen trace that cannot be used to change the tree', async () => {
    const { search } = await f5AfterThree();
    const trace = await simulateChecked(search);
    const after = search.describe();
    expect(() => {
      (trace.path as unknown as string[])[0] = 'a2a3';
    }).toThrow(TypeError);
    expect(() => {
      (trace as { kind: string }).kind = 'expanded';
    }).toThrow(TypeError);
    expect(() => {
      (trace.leafValue as { value: number }).value = 1;
    }).toThrow(TypeError);
    expect(search.describe()).toEqual(after);
  });
});

describe('F7 reentrancy', () => {
  it('rejects simulations requested from inside evaluate, while reads see the tree as it was before', async () => {
    const good = scriptedEvaluator(F5_TABLE);
    let search: SerialMcts | undefined;
    let calls = 0;
    const inner: Promise<unknown>[] = [];
    let duringEvaluate: unknown;
    let simulationsDuringEvaluate = -1;
    const evaluator: Evaluator = {
      evaluate(states) {
        calls++;
        if (calls === 5 && search !== undefined) {
          inner.push(search.runSimulation(), search.runSimulations(1));
          duringEvaluate = search.describe();
          simulationsDuringEvaluate = search.simulations;
        }
        return good.evaluate(states);
      },
      async dispose() {},
    };
    search = await SerialMcts.create(ChessState.initial(), evaluator, C1);
    await runChecked(search, 3);
    const before = search.describe();

    const fourth = await simulateChecked(search);
    expect(pathOf(fourth)).toBe(UNINTERRUPTED_FOURTH);
    expect(inner).toHaveLength(2);
    for (const promise of inner) await expectMctsError(promise, 'reentrant-call');
    expect(duringEvaluate).toEqual(before);
    expect(simulationsDuringEvaluate).toBe(3);
    expect(search.simulations).toBe(4);
  });

  it('rejects a second simulation started before the first settles, and the first completes normally', async () => {
    const { search } = await f5AfterThree();
    const first = search.runSimulation();
    const second = search.runSimulation();
    const batch = search.runSimulations(2);
    await expectMctsError(second, 'reentrant-call');
    await expectMctsError(batch, 'reentrant-call');
    expect(pathOf(await first)).toBe(UNINTERRUPTED_FOURTH);
    expect(search.simulations).toBe(4);
    assertTreeInvariants(search);
  });
});

describe('simulation budgets', () => {
  it('rejects counts that are not nonnegative safe integers', async () => {
    const search = await SerialMcts.create(ChessState.initial(), new UniformEvaluator(), C1);
    for (const count of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53, '3' as unknown as number]) {
      await expectMctsError(search.runSimulations(count), 'invalid-budget');
    }
    expect(search.simulations).toBe(0);
  });

  it('runs exactly count simulations, and 0 is a no-op', async () => {
    let search: SerialMcts | undefined;
    const checking = invariantCheckingEvaluator(scriptedEvaluator(F5_TABLE), () => search);
    const evaluator = countingEvaluator(checking);
    search = await SerialMcts.create(ChessState.initial(), evaluator, C1);
    await search.runSimulations(0);
    expect([search.simulations, evaluator.calls]).toEqual([0, 1]);
    await search.runSimulations(5);
    assertTreeInvariants(search);
    // One check during each of the five simulations, each seeing the tree after the previous one, plus the final check above
    expect(checking.checks).toBe(5);
    expect([search.simulations, evaluator.calls, search.greedyAction()]).toEqual([5, 6, 'd2d4']);
  });

  it('keeps the simulations before a failure in a batch committed and propagates the error', async () => {
    const cause = new Error('fails on the fourth simulation');
    // Calls: root, then simulations 1–3 succeed, and simulation 4 fails
    let search: SerialMcts | undefined;
    const checking = invariantCheckingEvaluator(throwingEvaluator(scriptedEvaluator(F5_TABLE), 4, cause, 'async'), () => search);
    search = await SerialMcts.create(ChessState.initial(), checking, C1);
    const error = await expectMctsError(search.runSimulations(5), 'evaluator-failed');
    expect(error).toBeInstanceOf(MctsError);
    expect(error.cause).toBe(cause);
    expect(search.simulations).toBe(3);
    assertTreeInvariants(search);
  });
});

describe('F7 the trace is frozen before the tree is written (D10, §6.2 phase 3)', () => {
  // White-box: a failure injected exactly where the trace is frozen must find the tree untouched
  // If any statistic, child, or count were written before that point, describe() would differ afterwards
  it('a failure while freezing the trace leaves the tree and the simulation count unchanged', async () => {
    const { search } = await f5AfterThree();
    const before = search.describe();
    const realFreeze = Object.freeze;
    const injected = new Error('injected failure while freezing the trace');
    let armed = true;
    const isTrace = (value: unknown) =>
      typeof value === 'object' && value !== null && Object.keys(value).join(',') === 'path,kind,leafValue';
    const spy = vi.spyOn(Object, 'freeze').mockImplementation(((value: unknown) => {
      if (armed && isTrace(value)) {
        armed = false;
        throw injected;
      }
      return realFreeze(value);
    }) as typeof Object.freeze);
    try {
      const rejection = await search.runSimulation().then(
        () => undefined,
        (error: unknown) => error,
      );
      expect(rejection).toBe(injected);
      expect(armed).toBe(false);
    } finally {
      spy.mockRestore();
    }
    expect(search.describe()).toEqual(before);
    expect(search.simulations).toBe(3);
    assertTreeInvariants(search);
    expect(pathOf(await simulateChecked(search))).toBe(UNINTERRUPTED_FOURTH);
  });
});
