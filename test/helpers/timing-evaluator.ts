/**
 * Evaluator wrappers for the Milestone 3 Step 0 batched-MCTS measurement (test/mcts-bench/batched.mcts-bench.ts)
 *
 * None of these changes what an evaluator returns: each forwards the same states to its inner evaluator and resolves to the
 * inner evaluator's own result array, so the search sees identical evaluations and makes identical calls
 *
 * - timedEvaluator: records the enter and exit time and batch size of every call (Tier 1, plan §2), with optional hooks so the
 *   Tier 2 profiler can treat the call as a probe
 * - callRecorder: records the historyKey of every state in every call, so two runs can be compared call by call (plan §5)
 * - recordThroughEvaluator / replayEvaluator: record evaluations by stateKey, then serve them back at almost no cost (plan §3, §4)
 * - syntheticEvaluator: a deterministic, uneven source of evaluations, the same rule as hashedEvaluator in test/mcts/batched.test.ts
 */

import type { ChessState, Evaluation, Evaluator } from '../../src/index.js';
import { historyKey, wdlFromValue } from './mcts.js';

const now = (): number => performance.now();

/**
 * Identity of a state in a replay table shared across roots: its start FEN and the moves played from it
 * historyKey alone is not enough, because every root built with ChessState.fromFen has the same empty history as the start position
 */
export const stateKey = (state: ChessState): string => `${state.startFen}|${historyKey(state)}`;

export interface EvaluatorCallTiming {
  readonly enter: number;
  /** NaN until the inner promise settles */
  exit: number;
  readonly size: number;
  ok: boolean;
}

export interface TimedEvaluator extends Evaluator {
  readonly timings: EvaluatorCallTiming[];
}

export interface TimingHooks {
  readonly onEnter?: () => void;
  readonly onExit?: () => void;
}

/** Times every call from entry to the settling of the inner promise; the inner result or error is passed through unchanged */
export function timedEvaluator(inner: Evaluator, hooks: TimingHooks = {}): TimedEvaluator {
  const timings: EvaluatorCallTiming[] = [];
  return {
    timings,
    async evaluate(states) {
      const record: EvaluatorCallTiming = { enter: now(), exit: Number.NaN, size: states.length, ok: false };
      timings.push(record);
      hooks.onEnter?.();
      try {
        const result = await inner.evaluate(states);
        record.ok = true;
        return result;
      } finally {
        record.exit = now();
        hooks.onExit?.();
      }
    },
    dispose: () => inner.dispose(),
  };
}

export interface CallRecorder extends Evaluator {
  /** One entry per evaluate call, each the historyKey of every state in call order */
  readonly calls: string[][];
}

export function callRecorder(inner: Evaluator): CallRecorder {
  const calls: string[][] = [];
  return {
    calls,
    evaluate(states) {
      calls.push(states.map(historyKey));
      return inner.evaluate(states);
    },
    dispose: () => inner.dispose(),
  };
}

/**
 * Record-through cache for building a replay table (plan §3, §4)
 *
 * States already in the table are served from it; the others go to the inner evaluator in one call, in their batch order, and are
 * stored. A search run through this wrapper therefore sees exactly the evaluations a later replay of the same table will serve,
 * so the replay reproduces its tree and evaluator calls even when the inner evaluator is not deterministic
 */
export function recordThroughEvaluator(inner: Evaluator, table: Map<string, Evaluation>): Evaluator {
  return {
    async evaluate(states) {
      const missing = states.filter((state) => !table.has(stateKey(state)));
      if (missing.length > 0) {
        const result = await inner.evaluate(missing);
        if (!Array.isArray(result) || result.length !== missing.length) throw new Error(`record: inner evaluator returned ${String(result?.length)} evaluations for ${missing.length} states`);
        missing.forEach((state, i) => table.set(stateKey(state), result[i]!));
      }
      return states.map((state) => table.get(stateKey(state))!);
    },
    dispose: () => inner.dispose(),
  };
}

/**
 * Serves recorded evaluations by stateKey
 *
 * A state that was never recorded throws: the search only asks for it if its tree has diverged from the recording run,
 * which is itself a correctness failure of the instrumentation
 */
export function replayEvaluator(recorded: ReadonlyMap<string, Evaluation>): Evaluator {
  return {
    evaluate(states) {
      return Promise.resolve(
        states.map((state) => {
          const evaluation = recorded.get(stateKey(state));
          if (evaluation === undefined) throw new Error(`replay: no recorded evaluation for '${stateKey(state)}' (${state.fen()})`);
          return evaluation;
        }),
      );
    },
    async dispose() {},
  };
}

function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Uneven priors and dyadic values for any position, so trees branch unevenly; rejects terminal states */
export function syntheticEvaluator(): Evaluator {
  return {
    async evaluate(states: readonly ChessState[]) {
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
