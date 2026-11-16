/**
 * Evaluator for lc0 networks: encodes positions, runs the network once per batch and turns logits into priors
 *
 * The network scores all 1858 policy entries; priors come from a softmax over the legal moves' logits only,
 * which is the mask-and-renormalize step of AZ17 Methods › Representation and of lc0's search
 * The softmax is exact float64 rather than lc0's FastExp approximation, so priors differ from lc0's printed P by up to ~0.07 points
 */

import type { MoveId } from '../../chess/move.js';
import type { ChessState } from '../../chess/state.js';
import type { Evaluation, Evaluator, Wdl } from '../contract.js';
import { LC0_INPUT_SIZE, encodeClassical112 } from './encoding.js';
import { Lc0Error } from './errors.js';
import { positionFens } from './history.js';
import type { Lc0Network } from './network.js';
import { DEFAULT_LC0_OPTIONS, type Lc0ModelOptions } from './options.js';
import { LC0_POLICY_SIZE, lc0PolicyIndex } from './policy.js';

export class Lc0Evaluator implements Evaluator {
  readonly #network: Lc0Network;
  readonly #options: Lc0ModelOptions;

  constructor(network: Lc0Network, options: Lc0ModelOptions = DEFAULT_LC0_OPTIONS) {
    this.#network = network;
    this.#options = options;
  }

  /**
   * Evaluates all states with a single network call
   *
   * A state without legal moves still gets the network's WDL, with an empty prior map
   *
   * @throws Lc0Error with code 'invalid-history', 'unmapped-move' or 'invalid-network-output'
   */
  async evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]> {
    if (states.length === 0) return [];
    const planes = new Float32Array(states.length * LC0_INPUT_SIZE);
    states.forEach((state, i) => encodeClassical112(positionFens(state), planes, i * LC0_INPUT_SIZE));

    const output = await this.#network.run(planes, states.length);
    return states.map((state, i) => ({
      priors: this.#priors(state, output.policy.subarray(i * LC0_POLICY_SIZE, (i + 1) * LC0_POLICY_SIZE)),
      wdl: toWdl(output.wdl, i),
    }));
  }

  async dispose(): Promise<void> {
    await this.#network.dispose?.();
  }

  #priors(state: ChessState, logits: Float32Array): ReadonlyMap<MoveId, number> {
    const moves = state.legalMoves();
    const temperature = this.#options.policyTemperature;
    const scaled = moves.map((move) => logits[lc0PolicyIndex(move, state.sideToMove)]! / temperature);
    const max = Math.max(...scaled);
    const weights = scaled.map((x) => Math.exp(x - max));
    const sum = weights.reduce((total, w) => total + w, 0);
    if (moves.length > 0 && !(sum > 0 && Number.isFinite(sum))) {
      throw new Lc0Error('invalid-network-output', `Policy logits for ${state.fen()} are not finite`);
    }
    return new Map(moves.map((move, i) => [move.id, weights[i]! / sum]));
  }
}

function toWdl(wdl: Float32Array, i: number): Wdl {
  const [w, d, l] = [wdl[3 * i]!, wdl[3 * i + 1]!, wdl[3 * i + 2]!];
  if (![w, d, l].every((x) => Number.isFinite(x) && x >= 0 && x <= 1)) {
    throw new Lc0Error('invalid-network-output', `WDL output ${w}, ${d}, ${l} is not a probability triple`);
  }
  return { w, d, l };
}
