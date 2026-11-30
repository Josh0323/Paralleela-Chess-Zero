// The search's scalar value is v = w − l, the expected game outcome for the side to move
// Evaluator output that fails validation is rejected, never repaired

import type { ChessState } from '../chess/state.js';
import type { Evaluator, Wdl } from '../engine/contract.js';
import { assertUnitValue } from '../search/errors.js';
import { PRIOR_SUM_TOLERANCE, validatePriorDistribution } from '../search/priors.js';
import { MctsError } from './errors.js';

export interface LeafEvaluation {
  /** In the state's legalMoveIds() order */
  readonly priors: readonly number[];
  /** w − l, for the side to move */
  readonly value: number;
  readonly wdl: Wdl;
}

function wdlValue(wdl: Wdl): number {
  return wdl.w - wdl.l;
}

export async function readEvaluation(state: ChessState, evaluator: Evaluator): Promise<LeafEvaluation> {
  return (await readEvaluations([state], evaluator))[0]!;
}

export async function readEvaluations(states: readonly ChessState[], evaluator: Evaluator): Promise<readonly LeafEvaluation[]> {
  let result: unknown;
  try {
    result = await evaluator.evaluate(states);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new MctsError('evaluator-failed', `Evaluator failed: ${reason}`, { cause: error });
  }

  if (!Array.isArray(result) || result.length !== states.length) {
    const shape = Array.isArray(result) ? `an array of length ${result.length}` : String(result);
    throw new MctsError('invalid-evaluation', `Evaluator must return an array of ${states.length} evaluations, received ${shape}`);
  }
  return states.map((state, i) => checkEvaluation(state, result[i]));
}

function checkEvaluation(state: ChessState, evaluation: unknown): LeafEvaluation {
  if (typeof evaluation !== 'object' || evaluation === null) {
    throw new MctsError('invalid-evaluation', `Evaluation must be an object, received ${String(evaluation)}`);
  }
  const { priors, wdl } = evaluation as { priors?: unknown; wdl?: unknown };

  const legal = state.legalMoveIds();
  if (!(priors instanceof Map)) {
    throw new MctsError('invalid-evaluation', 'Evaluation priors must be a Map keyed by MoveId');
  }
  // Equal sizes plus every legal move present means the key set is exactly the legal set
  if (priors.size !== legal.length) {
    throw new MctsError(
      'invalid-evaluation',
      `Evaluation priors cover ${priors.size} moves, but ${state.fen()} has ${legal.length} legal moves`,
    );
  }
  const aligned = legal.map((move) => {
    if (!priors.has(move)) {
      throw new MctsError('invalid-evaluation', `Evaluation priors are missing the legal move ${move} in ${state.fen()}`);
    }
    return priors.get(move) as number;
  });
  validatePriorDistribution(aligned);

  const checked = readWdl(wdl);
  const value = wdlValue(checked);
  assertUnitValue(value, 'Evaluator value w − l');
  return Object.freeze({ priors: Object.freeze(aligned), value, wdl: checked });
}

function readWdl(wdl: unknown): Wdl {
  if (typeof wdl !== 'object' || wdl === null) {
    throw new MctsError('invalid-evaluation', `Evaluation wdl must be an object, received ${String(wdl)}`);
  }
  const { w, d, l } = wdl as { w?: unknown; d?: unknown; l?: unknown };
  for (const [name, component] of [['w', w], ['d', d], ['l', l]] as const) {
    if (typeof component !== 'number' || !Number.isFinite(component) || component < 0 || component > 1) {
      throw new MctsError('invalid-evaluation', `Evaluation wdl.${name} must be a finite number in [0, 1], received ${String(component)}`);
    }
  }
  const checked = Object.freeze({ w: w as number, d: d as number, l: l as number });
  const sum = checked.w + checked.d + checked.l;
  if (!(Math.abs(sum - 1) <= PRIOR_SUM_TOLERANCE)) {
    throw new MctsError('invalid-evaluation', `Evaluation wdl must sum to 1 within ${PRIOR_SUM_TOLERANCE}, but it sums to ${sum}`);
  }
  return checked;
}
