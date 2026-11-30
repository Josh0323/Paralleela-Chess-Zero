/**
 * F7 backup-failure case: a failure in phase 3, after a successful evaluation, leaves the tree untouched
 *
 * No public input can make backupPath fail once the leaf has been evaluated: players always alternate,
 * the leaf value is already validated, and N cannot approach 2^53 in a feasible test
 * The failure is therefore injected by partially mocking src/search's value module, so no production test seam exists
 * vi.mock applies to this whole file, which is why this case lives on its own
 */

import { describe, expect, it, vi } from 'vitest';

import { ChessState } from '../../src/index.js';
import { SerialMcts, assertTreeInvariants } from '../../src/mcts/index.js';
import { C1, F5_TABLE } from '../fixtures/mcts.js';
import { countingEvaluator, edgeAt, pathOf, runChecked, scriptedEvaluator, simulateChecked } from '../helpers/mcts.js';

const injection = vi.hoisted(() => ({ armed: false, error: new Error('injected backup failure'), calls: 0 }));

vi.mock('../../src/search/value.js', async (importOriginal) => {
  const real = await importOriginal<typeof import('../../src/search/value.js')>();
  return {
    ...real,
    backupPath: (...args: Parameters<typeof real.backupPath>) => {
      injection.calls++;
      if (injection.armed) {
        injection.armed = false;
        throw injection.error;
      }
      return real.backupPath(...args);
    },
  };
});

describe('F7 failure after the evaluation', () => {
  it('rejects with the injected error unchanged, keeps the tree and count, and recovers on the next simulation', async () => {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const search = await SerialMcts.create(ChessState.initial(), evaluator, C1);
    await runChecked(search, 3);
    const before = search.describe();
    const callsBefore = injection.calls;

    injection.armed = true;
    const rejection = await search.runSimulation().then(
      () => undefined,
      (error: unknown) => error,
    );
    // src/search errors propagate unchanged, so the injected object itself arrives
    expect(rejection).toBe(injection.error);
    expect(injection.calls).toBe(callsBefore + 1);
    // Simulation 4's leaf was evaluated before the backup failed: root plus four leaves
    expect(evaluator.calls).toBe(5);
    expect(search.simulations).toBe(3);
    expect(search.describe()).toEqual(before);
    expect(edgeAt(search.describe(), 'd2d4 d7d5 c2c4')).toMatchObject({ visits: 0, child: null });
    assertTreeInvariants(search);

    // The discarded leaf is evaluated again, and the search continues exactly as F5
    expect(pathOf(await simulateChecked(search))).toBe('d2d4 d7d5 c2c4');
    expect(evaluator.calls).toBe(6);
    expect(pathOf(await simulateChecked(search))).toBe('e2e4 e7e5');
    expect(edgeAt(search.describe(), 'e2e4')).toMatchObject({ visits: 2, totalValue: -0.5 });
    expect(edgeAt(search.describe(), 'd2d4')).toMatchObject({ visits: 3, totalValue: 1 });
  });

  it('reaches the search through the Stage 1 barrel, so the mock is genuinely in effect', async () => {
    const search = await SerialMcts.create(ChessState.initial(), scriptedEvaluator(F5_TABLE), C1);
    const callsBefore = injection.calls;
    await search.runSimulation();
    assertTreeInvariants(search);
    expect(injection.calls).toBe(callsBefore + 1);
  });
});
