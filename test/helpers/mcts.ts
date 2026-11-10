/**
 * Test-only evaluators and checks for the serial MCTS core
 *
 * Every evaluator implements the engine contract's Evaluator and resolves deterministically
 * Scripted values reach the search as wdlFromValue(v), which is exact for the dyadic values used in the fixtures
 */

import { expect } from 'vitest';

import { ChessState, SearchError, type Evaluation, type Evaluator, type MoveId, type SearchErrorCode, type Wdl } from '../../src/index.js';
import {
  MctsError,
  assertTreeInvariants,
  type MctsErrorCode,
  type SerialMcts,
  type SimulationTrace,
  type TreeView,
  type TreeViewEdge,
} from '../../src/mcts/index.js';

/** { w: (1 + v)/2, d: 0, l: (1 − v)/2 }, so w − l = v exactly for dyadic v */
export function wdlFromValue(value: number): Wdl {
  return { w: (1 + value) / 2, d: 0, l: (1 - value) / 2 };
}

/** Uniform priors over the legal moves of a state */
export function uniformPriors(state: ChessState): Map<MoveId, number> {
  const legal = state.legalMoveIds();
  return new Map(legal.map((move) => [move, 1 / legal.length]));
}

export interface ScriptEntry {
  /** Listed moves get these priors and unlisted legal moves get 0; omitted means uniform priors */
  readonly priors?: Readonly<Record<string, number>>;
  readonly value: number;
  /** Overrides wdlFromValue(value) */
  readonly wdl?: Wdl;
}

export interface ScriptOptions {
  /** Value for states missing from the table, which get uniform priors */
  readonly fallbackValue?: number;
  /** Table key of a state; the default is the move path from startFen */
  readonly key?: (state: ChessState) => string;
}

export const historyKey = (state: ChessState): string => state.history().join(' ');

export function scriptedEvaluation(state: ChessState, table: Readonly<Record<string, ScriptEntry>>, options: ScriptOptions = {}): Evaluation {
  const entry = table[(options.key ?? historyKey)(state)];
  const legal = state.legalMoveIds();
  if (entry === undefined) {
    return { priors: uniformPriors(state), wdl: wdlFromValue(options.fallbackValue ?? 0) };
  }
  const priors = entry.priors;
  return {
    priors: new Map(legal.map((move) => [move, priors === undefined ? 1 / legal.length : (priors[move] ?? 0)])),
    wdl: entry.wdl ?? wdlFromValue(entry.value),
  };
}

export function scriptedEvaluator(table: Readonly<Record<string, ScriptEntry>>, options: ScriptOptions = {}): Evaluator {
  return {
    async evaluate(states) {
      return states.map((state) => scriptedEvaluation(state, table, options));
    },
    async dispose() {},
  };
}

export interface CountingEvaluator extends Evaluator {
  readonly calls: number;
  readonly batchSizes: readonly number[];
  readonly histories: readonly string[];
  readonly fens: readonly string[];
}

/** Records every call and rejects a terminal state or a batch whose size is not 1 (I9) */
export function countingEvaluator(inner: Evaluator): CountingEvaluator {
  const batchSizes: number[] = [];
  const histories: string[] = [];
  const fens: string[] = [];
  return {
    get calls() {
      return batchSizes.length;
    },
    batchSizes,
    histories,
    fens,
    async evaluate(states) {
      batchSizes.push(states.length);
      for (const state of states) {
        histories.push(historyKey(state));
        fens.push(state.fen());
        if (state.isTerminal()) throw new Error(`I9: the evaluator received a terminal state ${state.fen()}`);
      }
      if (states.length !== 1) throw new Error(`I9: the evaluator received a batch of ${states.length}`);
      return inner.evaluate(states);
    },
    async dispose() {},
  };
}

/** Behaves like inner for `after` calls, then throws synchronously or rejects, according to mode */
export function throwingEvaluator(inner: Evaluator, after: number, error: unknown, mode: 'sync' | 'async'): Evaluator {
  let calls = 0;
  return {
    evaluate(states) {
      calls++;
      if (calls > after) {
        if (mode === 'sync') throw error;
        return Promise.reject(error);
      }
      return inner.evaluate(states);
    },
    async dispose() {},
  };
}

export type FaultKind =
  | 'missing-move'
  | 'extra-move'
  | 'priors-not-map'
  | 'empty-array'
  | 'two-results'
  | 'not-array'
  | 'non-object-element'
  | 'priors-sum-0.9'
  | 'prior-nan'
  | 'wdl-sum-0.9'
  | 'wdl-negative'
  | 'wdl-above-one'
  | 'wdl-nan'
  | 'wdl-missing';

/** The F7 fault table: each kind and the code the search must reject it with */
export const FAULTS: readonly { kind: FaultKind; code: MctsErrorCode | SearchErrorCode }[] = [
  { kind: 'missing-move', code: 'invalid-evaluation' },
  { kind: 'extra-move', code: 'invalid-evaluation' },
  { kind: 'priors-not-map', code: 'invalid-evaluation' },
  { kind: 'empty-array', code: 'invalid-evaluation' },
  { kind: 'two-results', code: 'invalid-evaluation' },
  { kind: 'not-array', code: 'invalid-evaluation' },
  { kind: 'non-object-element', code: 'invalid-evaluation' },
  { kind: 'priors-sum-0.9', code: 'invalid-distribution' },
  { kind: 'prior-nan', code: 'invalid-number' },
  { kind: 'wdl-sum-0.9', code: 'invalid-evaluation' },
  { kind: 'wdl-negative', code: 'invalid-evaluation' },
  { kind: 'wdl-above-one', code: 'invalid-evaluation' },
  { kind: 'wdl-nan', code: 'invalid-evaluation' },
  { kind: 'wdl-missing', code: 'invalid-evaluation' },
];

/** Returns one malformed evaluation derived from inner's correct one */
export function faultyEvaluator(inner: Evaluator, kind: FaultKind): Evaluator {
  return {
    async evaluate(states) {
      const [good] = await inner.evaluate(states);
      const priors = new Map(good!.priors);
      const first = [...priors.keys()][0]!;
      const scaled = new Map([...priors].map(([move, p]) => [move, p * 0.9]));
      const malformed: Record<FaultKind, unknown> = {
        'missing-move': [{ ...good, priors: (priors.delete(first), priors) }],
        'extra-move': [{ ...good, priors: new Map([...good!.priors, ['a1a1', 0]]) }],
        'priors-not-map': [{ ...good, priors: Object.fromEntries(good!.priors) }],
        'empty-array': [],
        'two-results': [good, good],
        'not-array': null,
        'non-object-element': [42],
        'priors-sum-0.9': [{ ...good, priors: scaled }],
        'prior-nan': [{ ...good, priors: new Map([...good!.priors].map(([move, p], i) => [move, i === 0 ? Number.NaN : p])) }],
        'wdl-sum-0.9': [{ ...good, wdl: { w: 0.4, d: 0.1, l: 0.4 } }],
        'wdl-negative': [{ ...good, wdl: { w: 0.75, d: 0.5, l: -0.25 } }],
        'wdl-above-one': [{ ...good, wdl: { w: 1.5, d: 0, l: 0 } }],
        'wdl-nan': [{ ...good, wdl: { w: Number.NaN, d: 0, l: 0.5 } }],
        'wdl-missing': [{ priors: good!.priors }],
      };
      return malformed[kind] as readonly Evaluation[];
    },
    async dispose() {},
  };
}

/** Awaits a promise and checks that it rejects with an MctsError of the given code */
export async function expectMctsError(promise: Promise<unknown>, code: MctsErrorCode): Promise<MctsError> {
  const error = await promise.then(
    () => undefined,
    (thrown: unknown) => thrown,
  );
  expect(error).toBeInstanceOf(MctsError);
  expect((error as MctsError).code).toBe(code);
  return error as MctsError;
}

/** Awaits a promise and checks that it rejects with an MctsError or SearchError of the given code */
export async function expectCode(promise: Promise<unknown>, code: MctsErrorCode | SearchErrorCode): Promise<unknown> {
  const error = await promise.then(
    () => undefined,
    (thrown: unknown) => thrown,
  );
  expect(error instanceof MctsError || error instanceof SearchError).toBe(true);
  expect((error as MctsError | SearchError).code).toBe(code);
  return error;
}

/** Every edge of a view, keyed by the space-joined path from the root to the edge's action */
export function flattenEdges(view: TreeView, prefix: readonly string[] = [], into = new Map<string, TreeViewEdge>()): Map<string, TreeViewEdge> {
  for (const edge of view.edges) {
    const path = [...prefix, edge.action];
    into.set(path.join(' '), edge);
    if (edge.child !== null) flattenEdges(edge.child, path, into);
  }
  return into;
}

/** The edge at the end of a path of actions from the root */
export function edgeAt(view: TreeView, path: string): TreeViewEdge {
  const edge = flattenEdges(view).get(path);
  if (edge === undefined) throw new Error(`No edge at ${path}`);
  return edge;
}

/** Number of expanded nodes in a view, which must equal the evaluator call count (I9) */
export function countExpanded(view: TreeView): number {
  let count = view.kind === 'expanded' ? 1 : 0;
  for (const edge of view.edges) if (edge.child !== null) count += countExpanded(edge.child);
  return count;
}

/**
 * Runs one simulation and checks the per-simulation guarantees
 *
 * assertTreeInvariants passes (I1–I8, I13)
 * Every prior that existed before is unchanged (I7, the half the checker cannot see)
 * Exactly the edges on trace.path gained one visit, and every other existing edge kept its count (I10)
 * The trace, its path, and its leaf value are frozen
 */
export async function simulateChecked(search: SerialMcts): Promise<SimulationTrace> {
  const before = flattenEdges(search.describe());
  const trace = await search.runSimulation();
  assertTreeInvariants(search);
  const after = flattenEdges(search.describe());
  const onPath = new Set(trace.path.map((_, i) => trace.path.slice(0, i + 1).join(' ')));
  for (const [path, edge] of before) {
    const next = after.get(path);
    expect(next, `edge ${path} disappeared`).toBeDefined();
    expect(next!.prior, `prior of ${path}`).toBe(edge.prior);
    expect(next!.visits, `visits of ${path}`).toBe(edge.visits + (onPath.has(path) ? 1 : 0));
  }
  for (const path of onPath) expect(before.has(path), `trace edge ${path} existed before the simulation`).toBe(true);
  expect(Object.isFrozen(trace)).toBe(true);
  expect(Object.isFrozen(trace.path)).toBe(true);
  expect(Object.isFrozen(trace.leafValue)).toBe(true);
  return trace;
}

/** Runs count checked simulations and returns their traces */
export async function runChecked(search: SerialMcts, count: number): Promise<SimulationTrace[]> {
  const traces: SimulationTrace[] = [];
  for (let i = 0; i < count; i++) traces.push(await simulateChecked(search));
  return traces;
}

export const pathOf = (trace: SimulationTrace): string => trace.path.join(' ');

/**
 * Runs assertTreeInvariants on every evaluate call, which happens between committed simulations
 *
 * runSimulations has no hook between simulations, but reads are allowed while one is pending,
 * so the check during simulation k sees the tree after simulations 1..k−1; callers check once more after the batch
 */
export function invariantCheckingEvaluator(inner: Evaluator, search: () => SerialMcts | undefined): Evaluator & { readonly checks: number } {
  let checks = 0;
  return {
    get checks() {
      return checks;
    },
    evaluate(states) {
      const target = search();
      if (target !== undefined) {
        assertTreeInvariants(target);
        checks++;
      }
      return inner.evaluate(states);
    },
    async dispose() {},
  };
}

/** Sets flag.aborted = true during evaluate call number onCall (1-based, the root evaluation being call 1), otherwise defers to inner */
export function abortingEvaluator(inner: Evaluator, flag: { aborted: boolean }, onCall: number): Evaluator {
  let calls = 0;
  return {
    evaluate(states) {
      calls++;
      if (calls === onCall) flag.aborted = true;
      return inner.evaluate(states);
    },
    async dispose() {},
  };
}
