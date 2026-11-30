/**
 * Workloads of the Milestone 3 Phase A tests (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13)
 *
 * The roots are those of the Step 0 harness (test/mcts-bench/batched.mcts-bench.ts), which are the roots of test/mcts/batched.test.ts
 * plus a seeded midgame; they are rebuilt here so that no Milestone 2 or Step 0 file changes
 * The evaluator is the deterministic synthetic hash evaluator of test/helpers/timing-evaluator.ts, wrapped to record every call
 */

import { ChessState, PMCTS_V4_TABLE1_PUCT, createRng, type Evaluation, type Evaluator, type PuctOptions } from '../../src/index.js';
import { C1, F2_FEN, F4_FEN, FOOLS_MATE } from '../fixtures/mcts.js';
import { playAll } from './assertions.js';
import { stateKey, syntheticEvaluator } from './timing-evaluator.js';

const MIDGAME_SEED = 565;
const MIDGAME_PLIES = 20;

function seededMidgame(): ChessState {
  for (let seed = MIDGAME_SEED; ; seed++) {
    const rng = createRng(seed);
    let state = ChessState.initial();
    for (let ply = 0; ply < MIDGAME_PLIES && !state.isTerminal(); ply++) {
      const legal = state.legalMoveIds();
      state = state.play(legal[Math.floor(rng() * legal.length)]!);
    }
    if (!state.isTerminal()) return state;
  }
}

/** The six G16 roots, in the order of the specification */
export const DESCENT_ROOTS: readonly (readonly [string, ChessState])[] = Object.freeze([
  ['start', ChessState.initial()],
  ['middlegame', playAll(ChessState.initial(), ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'b5a4', 'g8f6'])],
  ['seeded-midgame', seededMidgame()],
  ['mate-in-one-black', playAll(ChessState.initial(), FOOLS_MATE.slice(0, 3))],
  ['mate-in-one-white', ChessState.fromFen(F4_FEN)],
  ['fifty-move-one-ply', ChessState.fromFen(F2_FEN)],
] as const);

export const DESCENT_PUCTS: readonly (readonly [string, PuctOptions])[] = Object.freeze([
  ['pmcts-v4', { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 }],
  ['c1', C1.puct],
] as const);

export const DESCENT_BATCHES: readonly number[] = Object.freeze([1, 16, 64]);
export const DESCENT_NODES: readonly number[] = Object.freeze([100, 800]);

export interface DescentConfig {
  readonly key: string;
  readonly root: ChessState;
  readonly puct: PuctOptions;
  readonly batchSize: number;
  readonly nodes: number;
}

/** The 72-search G16 grid: 6 roots × B ∈ {1, 16, 64} × nodes ∈ {100, 800} × 2 PUCT options */
export function descentGrid(filter: { roots?: readonly string[]; batches?: readonly number[]; nodes?: readonly number[] } = {}): DescentConfig[] {
  const out: DescentConfig[] = [];
  for (const [rootName, root] of DESCENT_ROOTS) {
    if (filter.roots !== undefined && !filter.roots.includes(rootName)) continue;
    for (const [puctName, puct] of DESCENT_PUCTS) {
      for (const nodes of filter.nodes ?? DESCENT_NODES) {
        for (const batchSize of filter.batches ?? DESCENT_BATCHES) {
          out.push({ key: `${rootName}|B${batchSize}|N${nodes}|${puctName}`, root, puct, batchSize, nodes });
        }
      }
    }
  }
  return out;
}

export interface RecordingEvaluator extends Evaluator {
  /** stateKey of every state, per evaluator call */
  readonly calls: string[][];
}

export function recordingEvaluator(inner: Evaluator = syntheticEvaluator()): RecordingEvaluator {
  const calls: string[][] = [];
  return {
    calls,
    async evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]> {
      calls.push(states.map(stateKey));
      return inner.evaluate(states);
    },
    async dispose() {},
  };
}
