// The self-play network from training/ (model.py, exported by export.py): planes from the side to move in, a policy logit
// per column and win, draw and loss probabilities out; priors are a softmax over the legal columns' logits only

import type { Evaluation, Evaluator } from '../engine/contract.js';
import type { NetworkShape } from '../engine/lc0/network.js';
import { COLUMNS, ROWS, type Connect4State } from './state.js';

const CELLS = COLUMNS * ROWS;
export const CONNECT4_SHAPE: NetworkShape = Object.freeze({ input: [2, ROWS, COLUMNS], policy: COLUMNS });
export const CONNECT4_INPUT_SIZE = 2 * CELLS;

/** The side to move's discs, then the opponent's, each indexed row · COLUMNS + column with row 0 at the bottom, as
 * training/connect4.py encodes them */
export function encodeConnect4(state: Connect4State, out: Float32Array, offset = 0): void {
  for (let row = 0; row < ROWS; row++) {
    for (let column = 0; column < COLUMNS; column++) {
      const disc = state.cell(column, row);
      const cell = offset + row * COLUMNS + column;
      out[cell] = disc !== null && disc === state.sideToMove ? 1 : 0;
      out[cell + CELLS] = disc !== null && disc !== state.sideToMove ? 1 : 0;
    }
  }
}

export interface Connect4Network {
  /** batch × 7 policy logits and batch × 3 win, draw and loss probabilities, from planes written by encodeConnect4 */
  run(planes: Float32Array, batch: number): Promise<{ readonly policy: Float32Array; readonly wdl: Float32Array }>;
  dispose?(): Promise<void>;
}

export class Connect4Evaluator implements Evaluator<Connect4State> {
  readonly #network: Connect4Network;

  constructor(network: Connect4Network) {
    this.#network = network;
  }

  async evaluate(states: readonly Connect4State[]): Promise<readonly Evaluation[]> {
    if (states.length === 0) return [];
    const planes = new Float32Array(states.length * CONNECT4_INPUT_SIZE);
    states.forEach((state, i) => encodeConnect4(state, planes, i * CONNECT4_INPUT_SIZE));
    const { policy, wdl } = await this.#network.run(planes, states.length);
    return states.map((state, i) => {
      const moves = state.legalMoveIds();
      const logits = moves.map((move) => policy[i * COLUMNS + Number(move) - 1]!);
      const max = Math.max(...logits);
      const weights = logits.map((x) => Math.exp(x - max));
      const sum = weights.reduce((total, w) => total + w, 0);
      return {
        priors: new Map(moves.map((move, j) => [move, weights[j]! / sum])),
        wdl: { w: wdl[3 * i]!, d: wdl[3 * i + 1]!, l: wdl[3 * i + 2]! },
      };
    });
  }

  async dispose(): Promise<void> {
    await this.#network.dispose?.();
  }
}
