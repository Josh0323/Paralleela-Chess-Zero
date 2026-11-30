/**
 * The engine-contract adapter createSerialPuctSearch(): fixtures F9–F13
 *
 * F9 round trip and SearchResult mapping, F10 cancellation, F11 a single legal move, F12 rejected inputs, F13 throwing callbacks
 * Every successful result also passes expectContractResult, which checks the contract guarantees the UI relies on
 * The adapter's tree is private to each call, so expected visits and Q values are the F5 numbers the core fixtures check
 */

import { describe, expect, it } from 'vitest';

import {
  ChessAdapterError,
  ChessState,
  PMCTS_V4_TABLE1_PUCT,
  compareMoveIds,
  type ChessStateSnapshot,
  type Evaluator,
  type SearchOptions,
  type SearchParams,
  type SearchProgress,
  type SearchResult,
} from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { MctsError, createSerialPuctSearch } from '../../src/mcts/index.js';
import { F2_FEN, F3_MOVES, F5_TABLE, FOOLS_MATE } from '../fixtures/mcts.js';
import { playAll } from '../helpers/assertions.js';
import { abortingEvaluator, countingEvaluator, expectCode, expectMctsError, faultyEvaluator, scriptedEvaluator, throwingEvaluator } from '../helpers/mcts.js';

const search = createSerialPuctSearch();
const initial = ChessState.initial();

/** The F9 parameters: constant c_puct 1, unvisitedValue 0, temperature 0, 5 nodes */
const params = (overrides: Partial<SearchParams> = {}): SearchParams => ({
  algorithm: 'puct',
  backend: 'cpu',
  nodes: 5,
  exploration: { kind: 'constant', cPuct: 1 },
  unvisitedValue: 0,
  moveTemperature: 0,
  seed: 42,
  ...overrides,
});

/** Options that record every yieldNow and onProgress call, with optional hooks */
function recording(hooks: { onYield?: (call: number) => void; onProgress?: (call: number) => void; signal?: { aborted: boolean } } = {}) {
  const progress: SearchProgress[] = [];
  let yields = 0;
  const options: SearchOptions = {
    ...(hooks.signal ? { signal: hooks.signal } : {}),
    yieldNow: async () => {
      yields++;
      hooks.onYield?.(yields);
    },
    onProgress: (payload) => {
      expect(Object.isFrozen(payload)).toBe(true);
      progress.push(payload);
      hooks.onProgress?.(progress.length);
    },
  };
  return { options, progress, yields: () => yields };
}

function expectDeepFrozen(value: unknown): void {
  if (typeof value !== 'object' || value === null) return;
  expect(Object.isFrozen(value)).toBe(true);
  for (const child of Object.values(value)) expectDeepFrozen(child);
}

/** Contract guarantees that hold for every result, whatever the stop reason */
function expectContractResult(result: SearchResult, root: ChessState): void {
  const legal = root.legalMoveIds();
  expect(legal).toContain(result.move);
  expect([...result.children.map((child) => child.move)].sort(compareMoveIds)).toEqual([...legal].sort(compareMoveIds));
  for (let i = 1; i < result.children.length; i++) {
    const [a, b] = [result.children[i - 1]!, result.children[i]!];
    const ordered = a.visits !== b.visits ? a.visits > b.visits : a.prior !== b.prior ? a.prior > b.prior : compareMoveIds(a.move, b.move) < 0;
    expect(ordered, `children ${i - 1} and ${i} out of order`).toBe(true);
  }
  expect(result.children.reduce((sum, child) => sum + child.visits, 0)).toBe(result.nodes);
  expect(result.children[0]!.move).toBe(result.move);
  for (const child of result.children) expect(Number.isFinite(child.q)).toBe(true);
  expectDeepFrozen(result);
  expect(structuredClone(result)).toEqual(result);
}

const child = (result: SearchResult, move: string) => result.children.find((c) => c.move === move)!;

describe('F9 adapter round trip', () => {
  it('maps the F5 search onto SearchResult exactly', async () => {
    const result = await search(initial.snapshot(), params(), scriptedEvaluator(F5_TABLE));
    expectContractResult(result, initial);
    expect([result.move, result.nodes, result.stopReason]).toEqual(['d2d4', 5, 'budget']);
    expect(result.rootWdl).toEqual({ w: 0.5, d: 0, l: 0.5 });
    expect(result.children).toHaveLength(20);
    expect(result.children[0]).toEqual({ move: 'd2d4', visits: 3, q: 1 / 3, prior: 0.25 });
    expect(result.children[1]).toEqual({ move: 'e2e4', visits: 2, q: -0.25, prior: 0.75 });
    const rest = result.children.slice(2);
    expect(rest.every((c) => c.visits === 0 && c.prior === 0 && c.q === 0)).toBe(true);
    expect(rest.map((c) => c.move)).toEqual(initial.legalMoveIds().filter((move) => move !== 'd2d4' && move !== 'e2e4'));
    expect(rest[0]!.move).toBe('a2a3');
  });

  it('reports params.unvisitedValue as the Q of unvisited moves (U2 cross-check)', async () => {
    const result = await search(initial.snapshot(), params({ unvisitedValue: -0.5, nodes: 1 }), scriptedEvaluator(F5_TABLE));
    expectContractResult(result, initial);
    expect(result.children[0]).toEqual({ move: 'e2e4', visits: 1, q: -0.25, prior: 0.75 });
    expect(result.children.slice(1).every((c) => c.visits === 0 && c.q === -0.5)).toBe(true);
    expect(child(result, 'd2d4')).toEqual({ move: 'd2d4', visits: 0, q: -0.5, prior: 0.25 });
  });

  it('ignores the seed at temperature 0 and holds no state between calls', async () => {
    const first = await search(initial.snapshot(), params({ seed: 42 }), scriptedEvaluator(F5_TABLE));
    // A different request in between must not affect the next result from the same instance
    await search(ChessState.fromFen(F2_FEN).snapshot(), params({ nodes: 9 }), new UniformEvaluator());
    const again = await search(initial.snapshot(), params({ seed: 7 }), scriptedEvaluator(F5_TABLE));
    expect(again).toEqual(first);
    expect(await createSerialPuctSearch()(initial.snapshot(), params(), scriptedEvaluator(F5_TABLE))).toEqual(first);
  });

  it('reports Q from the root side to move, using the history carried by the snapshot', async () => {
    const rootA = playAll(initial, F3_MOVES);
    const evaluatorFor = (root: ChessState) =>
      scriptedEvaluator({ [root.fen()]: { priors: { f6g8: 1 }, value: 0.5 } }, { fallbackValue: 0.5, key: (state) => state.fen() });
    // Root A' keeps the game history, so f6g8 is a threefold draw scored 0 for black
    const withHistory = await search(rootA.snapshot(), params({ nodes: 1 }), evaluatorFor(rootA));
    expectContractResult(withHistory, rootA);
    expect(child(withHistory, 'f6g8')).toMatchObject({ visits: 1, q: 0 });
    // Root B has the same FEN without history, so f6g8 is evaluated as 0.5 for white, which is −0.5 for black
    const rootB = ChessState.fromFen(rootA.fen());
    const withoutHistory = await search(rootB.snapshot(), params({ nodes: 1 }), evaluatorFor(rootB));
    expect(child(withoutHistory, 'f6g8')).toMatchObject({ visits: 1, q: -0.5 });
  });

  // The core already copies the WDL when validating it, so this shows only that the evaluator's object never escapes
  it("reports the root WDL by value, never as the evaluator's own object", async () => {
    const wdl = { w: 0.625, d: 0.125, l: 0.25 };
    const evaluator: Evaluator = {
      async evaluate(states) {
        const legal = states[0]!.legalMoveIds();
        return [{ priors: new Map(legal.map((move) => [move, 1 / legal.length])), wdl }];
      },
      async dispose() {},
    };
    const result = await search(initial.snapshot(), params({ nodes: 1 }), evaluator);
    expect(result.rootWdl).toEqual(wdl);
    expect(result.rootWdl).not.toBe(wdl);
  });

  it('accepts a budget of exactly one simulation', async () => {
    const result = await search(initial.snapshot(), params({ nodes: 1 }), scriptedEvaluator(F5_TABLE));
    expectContractResult(result, initial);
    expect([result.move, result.nodes, result.stopReason]).toEqual(['e2e4', 1, 'budget']);
  });
});

describe('F10 cancellation', () => {
  async function f10(evaluator: Evaluator, hooks: Parameters<typeof recording>[0], root = initial, nodes = 5) {
    const recorder = recording(hooks);
    const result = await search(root.snapshot(), params({ nodes }), evaluator, recorder.options);
    expectContractResult(result, root);
    return { result, progress: recorder.progress, yields: recorder.yields() };
  }

  it('a: an abort that is already set runs no simulation and returns the highest-prior move', async () => {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const { result, progress, yields } = await f10(evaluator, { signal: { aborted: true } });
    expect([result.nodes, result.move, result.stopReason]).toEqual([0, 'e2e4', 'aborted']);
    expect(result.children.every((c) => c.visits === 0 && c.q === 0)).toBe(true);
    expect([evaluator.calls, yields, progress.length]).toEqual([1, 1, 0]);
    expect(evaluator.histories).toEqual(['']);
  });

  it('b: an abort raised between simulations stops before the next one', async () => {
    const signal = { aborted: false };
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const { result, progress, yields } = await f10(evaluator, { signal, onYield: (call) => call === 4 && (signal.aborted = true) });
    expect([result.nodes, result.move, result.stopReason]).toEqual([3, 'd2d4', 'aborted']);
    expect([child(result, 'e2e4').visits, child(result, 'd2d4').visits]).toEqual([1, 2]);
    expect(child(result, 'd2d4').q).toBe(0.3125);
    expect([evaluator.calls, yields]).toEqual([4, 4]);
    expect(progress.map((p) => p.nodes)).toEqual([1, 2, 3]);
    expect(progress.at(-1)!.best).toBe(result.move);
  });

  it('c: an abort raised during a simulation lets that simulation complete and commit', async () => {
    const signal = { aborted: false };
    const evaluator = countingEvaluator(abortingEvaluator(scriptedEvaluator(F5_TABLE), signal, 5));
    const { result, progress, yields } = await f10(evaluator, { signal });
    expect([result.nodes, result.move, result.stopReason]).toEqual([4, 'd2d4', 'aborted']);
    expect([child(result, 'e2e4').visits, child(result, 'd2d4').visits]).toEqual([1, 3]);
    expect([evaluator.calls, yields]).toEqual([5, 5]);
    expect(progress.map((p) => p.nodes)).toEqual([1, 2, 3, 4]);
    expect(progress.at(-1)!.best).toBe(result.move);
  });

  it('d: an abort raised during the last simulation still reports budget', async () => {
    const signal = { aborted: false };
    const evaluator = countingEvaluator(abortingEvaluator(scriptedEvaluator(F5_TABLE), signal, 6));
    const { result, progress, yields } = await f10(evaluator, { signal });
    expect([result.nodes, result.move, result.stopReason]).toEqual([5, 'd2d4', 'budget']);
    expect([child(result, 'e2e4').visits, child(result, 'd2d4').visits]).toEqual([2, 3]);
    expect([evaluator.calls, yields]).toEqual([6, 5]);
    expect(progress.map((p) => p.nodes)).toEqual([1, 2, 3, 4, 5]);
    expect(progress.at(-1)!.best).toBe(result.move);
  });

  it('e: an already-set abort runs no simulation even where one would need no evaluator call', async () => {
    const root = ChessState.fromFen(F2_FEN);
    const evaluator = countingEvaluator(new UniformEvaluator());
    const { result, progress, yields } = await f10(evaluator, { signal: { aborted: true } }, root, 50);
    expect([result.nodes, result.move, result.stopReason]).toEqual([0, 'a1a2', 'aborted']);
    expect(result.children).toHaveLength(20);
    expect(result.children.every((c) => c.visits === 0 && c.q === 0)).toBe(true);
    expect([evaluator.calls, yields, progress.length]).toEqual([1, 1, 0]);
    expect(evaluator.histories).toEqual(['']);
  });

  it('an abort raised during the root evaluation, before any simulation, runs no simulation', async () => {
    const signal = { aborted: false };
    const evaluator = countingEvaluator(abortingEvaluator(scriptedEvaluator(F5_TABLE), signal, 1));
    const { result, progress, yields } = await f10(evaluator, { signal });
    expect([result.nodes, result.move, result.stopReason]).toEqual([0, 'e2e4', 'aborted']);
    expect([evaluator.calls, yields, progress.length]).toEqual([1, 1, 0]);
  });

  it('works without any options, and with a signal but no callbacks', async () => {
    const plain = await search(initial.snapshot(), params(), scriptedEvaluator(F5_TABLE));
    const signalOnly = await search(initial.snapshot(), params(), scriptedEvaluator(F5_TABLE), { signal: { aborted: false } });
    expect(signalOnly).toEqual(plain);
    const abortedOnly = await search(initial.snapshot(), params(), scriptedEvaluator(F5_TABLE), { signal: { aborted: true } });
    expect([abortedOnly.nodes, abortedOnly.stopReason]).toEqual([0, 'aborted']);
  });
});

describe('F11 a single legal move', () => {
  const root = ChessState.fromFen('k7/8/8/8/8/8/1r6/K7 w - - 0 1');

  for (const aborted of [false, true]) {
    it(`${aborted ? 'F11b, with an abort already set' : 'F11'}: returns only-move after the root evaluation, with no yield or progress`, async () => {
      expect(root.legalMoveIds()).toEqual(['a1b2']);
      const evaluator = countingEvaluator(new UniformEvaluator());
      const recorder = recording({ signal: { aborted } });
      const result = await search(root.snapshot(), params({ nodes: 100 }), evaluator, recorder.options);
      expectContractResult(result, root);
      expect(result).toEqual({
        move: 'a1b2',
        rootWdl: { w: 0.5, d: 0, l: 0.5 },
        nodes: 0,
        children: [{ move: 'a1b2', visits: 0, q: 0, prior: 1 }],
        stopReason: 'only-move',
      });
      expect([evaluator.calls, recorder.yields(), recorder.progress.length]).toEqual([1, 0, 0]);
    });
  }
});

describe('F12 rejected inputs', () => {
  async function rejects(start: ChessStateSnapshot, p: SearchParams) {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const outcome = await search(start, p, evaluator).then(
      () => undefined,
      (error: unknown) => error,
    );
    expect(evaluator.calls, 'the evaluator must not be called').toBe(0);
    return outcome;
  }

  it('rejects a nonzero temperature, another algorithm or backend, or a non-object as unsupported-params', async () => {
    for (const bad of [
      params({ moveTemperature: 1 }),
      params({ moveTemperature: Number.NaN }),
      { ...params(), algorithm: 'pmcts' } as unknown as SearchParams,
      { ...params(), backend: 'gpu' } as unknown as SearchParams,
      null as unknown as SearchParams,
    ]) {
      const error = await rejects(initial.snapshot(), bad);
      expect(error).toBeInstanceOf(MctsError);
      expect((error as MctsError).code).toBe('unsupported-params');
    }
  });

  it('rejects a budget that is not a safe integer ≥ 1 as invalid-budget', async () => {
    for (const nodes of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53, '5' as unknown as number]) {
      const error = await rejects(initial.snapshot(), params({ nodes }));
      expect(error).toBeInstanceOf(MctsError);
      expect((error as MctsError).code, `nodes = ${String(nodes)}`).toBe('invalid-budget');
    }
  });

  it('propagates Stage 1 codes for a malformed unvisitedValue or exploration schedule', async () => {
    await expectCode(Promise.reject(await rejects(initial.snapshot(), params({ unvisitedValue: 2 }))), 'invalid-value');
    await expectCode(Promise.reject(await rejects(initial.snapshot(), params({ exploration: { kind: 'constant', cPuct: -1 } }))), 'invalid-exploration');
  });

  it('propagates Stage 0 invalid-snapshot for a snapshot that cannot be replayed', async () => {
    const error = await rejects({ startFen: initial.fen(), moves: ['e2e4', 'e2e4'] }, params());
    expect(error).toBeInstanceOf(ChessAdapterError);
    expect((error as ChessAdapterError).code).toBe('invalid-snapshot');
  });

  it('rejects a finished game as terminal-root, including a threefold draw that only the history reveals', async () => {
    const foolsMate = playAll(initial, FOOLS_MATE).snapshot();
    const threefold = playAll(initial, [...F3_MOVES, 'f6g8']);
    expect(threefold.status().kind).toBe('draw');
    expect(ChessState.fromFen(threefold.fen()).status().kind).toBe('ongoing');
    for (const start of [foolsMate, threefold.snapshot()]) {
      const error = await rejects(start, params());
      expect(error).toBeInstanceOf(MctsError);
      expect((error as MctsError).code).toBe('terminal-root');
    }
  });

  it('rejects a finished game as terminal-root even when an abort is already set', async () => {
    // Without the adapter's own check, the core would reject only once a simulation ran, and an abort skips every simulation
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const pending = search(playAll(initial, FOOLS_MATE).snapshot(), params(), evaluator, { signal: { aborted: true }, yieldNow: async () => {} });
    await expectMctsError(pending, 'terminal-root');
    expect(evaluator.calls).toBe(0);
  });

  it("accepts the UI's actual defaults, PMCTS_V4_TABLE1_PUCT with unvisitedValue 0 and temperature 0", async () => {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const result = await search(initial.snapshot(), params({ exploration: PMCTS_V4_TABLE1_PUCT }), evaluator);
    expectContractResult(result, initial);
    expect([result.nodes, result.stopReason, evaluator.calls]).toEqual([5, 'budget', 6]);
  });

  it('propagates evaluator failures with a self-contained message and never substitutes a fallback move', async () => {
    const cause = new Error('ONNX session lost');
    const failed = await expectMctsError(search(initial.snapshot(), params(), throwingEvaluator(scriptedEvaluator(F5_TABLE), 3, cause, 'async')), 'evaluator-failed');
    expect(failed.cause).toBe(cause);
    expect(failed.message).toContain('ONNX session lost');
    await expectMctsError(search(initial.snapshot(), params(), faultyEvaluator(scriptedEvaluator(F5_TABLE), 'missing-move')), 'invalid-evaluation');
  });
});

describe('F13 callbacks that throw', () => {
  it('a: a throwing onProgress rejects with that same error after its simulation committed, and nothing follows', async () => {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const boom = new Error('progress callback failed');
    const recorder = recording({
      onProgress: (call) => {
        if (call === 3) throw boom;
      },
    });
    const rejection = await search(initial.snapshot(), params(), evaluator, recorder.options).then(
      () => undefined,
      (error: unknown) => error,
    );
    expect(rejection).toBe(boom);
    expect([evaluator.calls, recorder.yields()]).toEqual([4, 3]);
    expect(recorder.progress).toEqual([
      { nodes: 1, best: 'e2e4' },
      { nodes: 2, best: 'e2e4' },
      { nodes: 3, best: 'd2d4' },
    ]);
  });

  it('b: a throwing yieldNow rejects with that same error, and nothing follows', async () => {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const boom = new Error('yield failed');
    const recorder = recording({
      onYield: (call) => {
        if (call === 2) throw boom;
      },
    });
    const rejection = await search(initial.snapshot(), params(), evaluator, recorder.options).then(
      () => undefined,
      (error: unknown) => error,
    );
    expect(rejection).toBe(boom);
    expect([evaluator.calls, recorder.yields()]).toEqual([2, 2]);
    expect(recorder.progress).toEqual([{ nodes: 1, best: 'e2e4' }]);
  });
});

describe('audit boundaries: error precedence (§9.2 order)', () => {
  // Each case combines two faults; the one the adapter checks first must win, and no evaluator call may happen
  const illegalSnapshot = { startFen: initial.fen(), moves: ['e2e4', 'e2e4'] };
  const foolsMate = () => playAll(initial, FOOLS_MATE).snapshot();
  const cases: [string, () => ChessStateSnapshot, SearchParams, (error: unknown) => void][] = [
    ['parameters before the snapshot', () => illegalSnapshot, params({ moveTemperature: 1 }), (e) => expect((e as MctsError).code).toBe('unsupported-params')],
    ['the budget before a finished game', foolsMate, params({ nodes: 0 }), (e) => expect((e as MctsError).code).toBe('invalid-budget')],
    ['the snapshot before Stage 1 option checks', () => illegalSnapshot, params({ unvisitedValue: 2 }), (e) => expect((e as ChessAdapterError).code).toBe('invalid-snapshot')],
    ['a finished game before Stage 1 option checks', foolsMate, params({ exploration: { kind: 'constant', cPuct: -1 } }), (e) => expect((e as MctsError).code).toBe('terminal-root')],
    [
      'algorithm before temperature, temperature before budget',
      () => initial.snapshot(),
      { ...params({ moveTemperature: 1, nodes: 0 }), algorithm: 'pmcts' } as unknown as SearchParams,
      (e) => expect((e as MctsError).message).toContain("algorithm 'puct'"),
    ],
  ];
  for (const [label, start, p, check] of cases) {
    it(label, async () => {
      const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
      const error = await search(start(), p, evaluator).then(
        () => undefined,
        (thrown: unknown) => thrown,
      );
      expect(error).toBeDefined();
      check(error);
      expect(evaluator.calls).toBe(0);
    });
  }
});

describe('audit boundaries: abort timing', () => {
  async function run(hooks: Parameters<typeof recording>[0]) {
    const evaluator = countingEvaluator(scriptedEvaluator(F5_TABLE));
    const recorder = recording(hooks);
    const result = await search(initial.snapshot(), params(), evaluator, recorder.options);
    expectContractResult(result, initial);
    return { result, calls: evaluator.calls, yields: recorder.yields(), progress: recorder.progress.map((p) => p.nodes) };
  }

  it('an abort raised in the first yieldNow runs no simulation', async () => {
    const signal = { aborted: false };
    const { result, calls, yields, progress } = await run({ signal, onYield: (call) => call === 1 && (signal.aborted = true) });
    expect([result.nodes, result.move, result.stopReason, calls, yields, progress]).toEqual([0, 'e2e4', 'aborted', 1, 1, []]);
  });

  it('an abort raised in the last yieldNow skips the last simulation and reports aborted, not budget', async () => {
    const signal = { aborted: false };
    const { result, calls, yields, progress } = await run({ signal, onYield: (call) => call === 5 && (signal.aborted = true) });
    expect([result.nodes, result.move, result.stopReason, calls, yields, progress]).toEqual([4, 'd2d4', 'aborted', 5, 5, [1, 2, 3, 4]]);
    expect([child(result, 'e2e4').visits, child(result, 'd2d4').visits]).toEqual([1, 3]);
  });

  it('an abort raised from onProgress keeps that committed simulation and stops before the next one', async () => {
    const signal = { aborted: false };
    const { result, calls, yields, progress } = await run({ signal, onProgress: (call) => call === 2 && (signal.aborted = true) });
    // After two F5 simulations e2e4 and d2d4 each have N = 1, and the larger prior wins the tie
    expect([result.nodes, result.move, result.stopReason, calls, yields, progress]).toEqual([2, 'e2e4', 'aborted', 3, 3, [1, 2]]);
  });
});
