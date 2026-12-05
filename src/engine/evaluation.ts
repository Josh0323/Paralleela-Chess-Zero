import type { ChessState, GameStatus } from '../chess/state.js';
import type { Evaluator, Wdl } from './contract.js';

// Evaluator output is checked and rejected, never repaired, so a network or masking bug cannot hide
export interface LeafEvaluation {
  /** In the state's legalMoveIds() order */
  readonly priors: readonly number[];
  /** w − l, for the side to move */
  readonly value: number;
  readonly wdl: Wdl;
}

// A float32 softmax can miss a sum of 1 by about 1e-7
const SUM_TOLERANCE = 1e-6;

export async function readEvaluations(states: readonly ChessState[], evaluator: Evaluator): Promise<LeafEvaluation[]> {
  const evaluations = await evaluator.evaluate(states);
  if (evaluations.length !== states.length) throw new Error(`Evaluator returned ${evaluations.length} evaluations for ${states.length} states`);
  return states.map((state, i) => {
    const { priors, wdl } = evaluations[i]!;
    const legal = state.legalMoveIds();
    const aligned = legal.map((move) => priors.get(move) ?? NaN);
    if (priors.size !== legal.length || !isDistribution(aligned)) {
      throw new Error(`Evaluator priors for ${state.fen()} must cover exactly the legal moves and sum to 1`);
    }
    const { w, d, l } = wdl;
    if (!isDistribution([w, d, l])) throw new Error(`Evaluator W/D/L for ${state.fen()} must be probabilities summing to 1`);
    return { priors: aligned, value: w - l, wdl: { w, d, l } };
  });
}

function isDistribution(probabilities: readonly number[]): boolean {
  let sum = 0;
  for (const p of probabilities) {
    if (!(p >= 0 && p <= 1)) return false;
    sum += p;
  }
  return Math.abs(sum - 1) <= SUM_TOLERANCE;
}

// For the side to move: checkmate means it is mated; every draw is 0, claimable ones included
export function terminalValue(status: GameStatus): number {
  if (status.kind === 'ongoing') throw new Error('An ongoing game has no terminal value');
  return status.kind === 'checkmate' ? -1 : 0;
}
