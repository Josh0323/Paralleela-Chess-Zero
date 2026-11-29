import { describe, expect, it } from 'vitest';

import { ChessState, PMCTS_V4_TABLE1_PUCT, type Evaluator, type SearchParams, type SearchProgress } from '../../src/index.js';
import { batchedTreeAccess } from '../../src/mcts/batched.js';
import { BatchedMcts, SerialMcts, createBatchedPuctSearch, createSerialPuctSearch, type BatchTrace } from '../../src/mcts/index.js';
import { checkTree } from '../../src/mcts/invariants.js';
import { C1, F2_FEN, F4_FEN, FOOLS_MATE } from '../fixtures/mcts.js';
import { playAll } from '../helpers/assertions.js';
import { edgeAt, expectMctsError, historyKey, wdlFromValue } from '../helpers/mcts.js';

function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

// Uneven priors and dyadic values for any position, so trees branch unevenly; rejects terminal states and records every call
function hashedEvaluator(): Evaluator & { readonly calls: string[][] } {
  const calls: string[][] = [];
  return {
    calls,
    async evaluate(states) {
      calls.push(states.map(historyKey));
      return states.map((state) => {
        if (state.isTerminal()) throw new Error(`terminal state sent to the evaluator: ${state.fen()}`);
        const legal = state.legalMoveIds();
        const weights = legal.map((move) => 1 + (hash(`${historyKey(state)} ${move}`) % 8));
        const total = weights.reduce((sum, w) => sum + w, 0);
        return {
          priors: new Map(legal.map((move, i) => [move, weights[i]! / total])),
          wdl: wdlFromValue(((hash(historyKey(state)) % 17) - 8) / 8),
        };
      });
    },
    async dispose() {},
  };
}

async function runChecked(search: BatchedMcts, simulations: number): Promise<BatchTrace[]> {
  const traces: BatchTrace[] = [];
  while (search.simulations < simulations) {
    traces.push(await search.runBatch(simulations - search.simulations));
    const { root, simulations: count } = batchedTreeAccess(search);
    checkTree(root, count);
  }
  return traces;
}

const ROOTS: [string, ChessState][] = [
  ['start position', ChessState.initial()],
  ['mate in one for black', playAll(ChessState.initial(), FOOLS_MATE.slice(0, 3))],
  ['mate in one for white', ChessState.fromFen(F4_FEN)],
  ['fifty-move rule one ply away', ChessState.fromFen(F2_FEN)],
  ['middlegame', playAll(ChessState.initial(), ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'b5a4', 'g8f6'])],
];

describe('BatchedMcts at batch size 1', () => {
  it.each(ROOTS)('builds the same tree as SerialMcts with the same evaluator calls (%s)', async (_, root) => {
    const serialEvaluator = hashedEvaluator();
    const batchedEvaluator = hashedEvaluator();
    const serial = await SerialMcts.create(root, serialEvaluator, C1);
    const batched = await BatchedMcts.create(root, batchedEvaluator, { ...C1, batchSize: 1 });
    await serial.runSimulations(60);
    await runChecked(batched, 60);
    expect(batched.describe()).toEqual(serial.describe());
    expect(batchedEvaluator.calls).toEqual(serialEvaluator.calls);
  });
});

describe('BatchedMcts with larger batches', () => {
  it('sends at most batchSize distinct, ongoing states per call and keeps every tree invariant', async () => {
    const evaluator = hashedEvaluator();
    const search = await BatchedMcts.create(ROOTS[4]![1], evaluator, { ...C1, batchSize: 8 });
    const traces = await runChecked(search, 200);
    const batches = evaluator.calls.slice(1);
    expect(batches.length).toBe(traces.filter((trace) => trace.evaluated > 0).length);
    for (const batch of batches) {
      expect(batch.length).toBeLessThanOrEqual(8);
      expect(new Set(batch).size).toBe(batch.length);
    }
    expect(traces.reduce((sum, trace) => sum + trace.simulations, 0)).toBe(200);
    expect(Math.max(...batches.map((batch) => batch.length))).toBe(8);
  });

  it('spreads the first batch over different root moves', async () => {
    const evaluator = hashedEvaluator();
    const search = await BatchedMcts.create(ChessState.initial(), evaluator, { ...C1, batchSize: 8 });
    const trace = await search.runBatch();
    expect(trace).toEqual({ simulations: 8, evaluated: 8, collided: false });
    expect(new Set(evaluator.calls[1]!.map((history) => history.split(' ')[0])).size).toBe(8);
  });

  it('stops gathering when a walk reaches a leaf already in the batch', async () => {
    const evaluator = hashedEvaluator();
    const search = await BatchedMcts.create(ChessState.initial(), evaluator, { ...C1, batchSize: 64 });
    const trace = await search.runBatch();
    expect(trace).toEqual({ simulations: 20, evaluated: 20, collided: true });
    expect(search.simulations).toBe(20);
  });

  it('cuts a batch to its limit', async () => {
    const search = await BatchedMcts.create(ChessState.initial(), hashedEvaluator(), { ...C1, batchSize: 8 });
    expect((await search.runBatch(3)).simulations).toBe(3);
    expect(search.simulations).toBe(3);
  });

  it('backs up terminal leaves without the evaluator and keeps finding the mate', async () => {
    const search = await BatchedMcts.create(ROOTS[1]![1], hashedEvaluator(), { ...C1, batchSize: 8 });
    const traces = await runChecked(search, 100);
    const mate = edgeAt(search.describe(), 'd8h4');
    expect(mate.child?.kind).toBe('terminal');
    expect(search.greedyAction()).toBe('d8h4');
    expect(traces.some((trace) => trace.simulations > trace.evaluated)).toBe(true);
  });

  it('commits nothing from a batch whose evaluator call fails, and leaves no virtual loss behind', async () => {
    const inner = hashedEvaluator();
    let fail = false;
    const flaky: Evaluator = {
      evaluate: (states) => (fail ? Promise.reject(new Error('device lost')) : inner.evaluate(states)),
      async dispose() {},
    };
    const search = await BatchedMcts.create(ChessState.initial(), flaky, { ...C1, batchSize: 8 });
    const before = search.describe();
    fail = true;
    await expectMctsError(search.runBatch(), 'evaluator-failed');
    expect(search.describe()).toEqual(before);
    expect(search.simulations).toBe(0);
    fail = false;
    await search.runBatch();

    const fresh = await BatchedMcts.create(ChessState.initial(), hashedEvaluator(), { ...C1, batchSize: 8 });
    await fresh.runBatch();
    expect(search.describe()).toEqual(fresh.describe());
  });

  it('rejects bad batch sizes and limits, and a second batch while one is pending', async () => {
    await expectMctsError(BatchedMcts.create(ChessState.initial(), hashedEvaluator(), { ...C1, batchSize: 0 }), 'invalid-options');
    await expectMctsError(BatchedMcts.create(ChessState.initial(), hashedEvaluator(), { ...C1, batchSize: 1.5 }), 'invalid-options');
    const search = await BatchedMcts.create(ChessState.initial(), hashedEvaluator(), { ...C1, batchSize: 4 });
    await expectMctsError(search.runBatch(0), 'invalid-budget');
    const pending = search.runBatch();
    await expectMctsError(search.runBatch(), 'reentrant-call');
    await pending;
    expect(search.simulations).toBe(4);
  });
});

describe('createBatchedPuctSearch', () => {
  const params = (nodes: number): SearchParams => ({
    algorithm: 'puct',
    backend: 'cpu',
    nodes,
    exploration: PMCTS_V4_TABLE1_PUCT,
    unvisitedValue: 0,
    moveTemperature: 0,
    seed: 1,
  });
  const start = ROOTS[4]![1].snapshot();

  it('returns exactly the serial result at batch size 1', async () => {
    const serial = await createSerialPuctSearch()(start, params(80), hashedEvaluator());
    const batched = await createBatchedPuctSearch(1)(start, params(80), hashedEvaluator());
    expect(batched).toEqual(serial);
  });

  it('spends exactly the node budget, calls back once per batch, and is deterministic', async () => {
    const evaluator = hashedEvaluator();
    const progress: SearchProgress[] = [];
    const search = createBatchedPuctSearch(16);
    const result = await search(start, params(37), evaluator, { onProgress: (p) => progress.push(p) });
    expect(result.nodes).toBe(37);
    expect(result.stopReason).toBe('budget');
    expect(progress.length).toBeLessThanOrEqual(evaluator.calls.length);
    expect(progress.at(-1)!.nodes).toBe(37);
    expect(await search(start, params(37), hashedEvaluator())).toEqual(result);
  });

  it('runs no batch when already aborted, and rejects a bad batch size', async () => {
    const result = await createBatchedPuctSearch(8)(start, params(50), hashedEvaluator(), { signal: { aborted: true } });
    expect(result.nodes).toBe(0);
    expect(result.stopReason).toBe('aborted');
    expect(() => createBatchedPuctSearch(0)).toThrow(/batchSize/);
  });
});
