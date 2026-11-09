import { ChessState } from '../chess/state.js';
import type { Evaluation, Evaluator, Search } from './contract.js';
import { createRng } from './rng.js';

// Uniform priors and value 0, the same outputs as lc0's `--backend=random --backend-opts=uniform=true`
export class UniformEvaluator implements Evaluator {
  async evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]> {
    return states.map((state) => {
      const ids = state.legalMoveIds();
      const p = ids.length > 0 ? 1 / ids.length : 0;
      return { priors: new Map(ids.map((id) => [id, p])), wdl: { w: 0.5, d: 0, l: 0.5 } };
    });
  }

  async dispose(): Promise<void> {}
}

export interface RandomMoverConfig {
  /** Busy-wait this long before answering, to simulate a CPU-heavy search */
  readonly thinkMs?: number;
  readonly misbehave?: 'ignore-abort' | 'throw';
}

export function createRandomMover(config: RandomMoverConfig = {}): Search {
  return async (start, params, evaluator, options = {}) => {
    const state = ChessState.fromSnapshot(start);
    const moves = state.legalMoveIds();
    if (moves.length === 0) {
      throw new Error(`No legal moves in ${state.fen()}`);
    }
    if (config.misbehave === 'throw') {
      throw new Error('Stub search crashed on purpose');
    }

    let aborted = false;
    const deadline = Date.now() + (config.thinkMs ?? 0);
    while (Date.now() < deadline) {
      if (config.misbehave === 'ignore-abort') continue;
      if (options.signal?.aborted) {
        aborted = true;
        break;
      }
      await options.yieldNow?.();
    }

    // Not a search: draws `nodes` samples from the priors and plays the most-sampled move,
    // so the result has the same shape as a real one (visits sum to nodes, sorted by visits)
    const [evaluation] = await evaluator.evaluate([state]);
    const priors = moves.map((id) => evaluation?.priors.get(id) ?? 1 / moves.length);
    const total = priors.reduce((sum, p) => sum + p, 0);
    const visits = moves.map(() => 0);
    const rng = createRng(params.seed);
    const nodes = Math.max(1, params.nodes);
    for (let n = 0; n < nodes; n++) {
      let u = rng() * total;
      let i = 0;
      while (i < moves.length - 1 && u >= priors[i]!) u -= priors[i++]!;
      visits[i]!++;
    }
    const children = moves
      .map((id, i) => ({ move: id, visits: visits[i]!, q: 0, prior: priors[i]! }))
      .sort((a, b) => b.visits - a.visits || b.prior - a.prior);
    return {
      move: children[0]!.move,
      rootWdl: evaluation?.wdl ?? null,
      nodes,
      children,
      stopReason: aborted ? 'aborted' : moves.length === 1 ? 'only-move' : 'budget',
    };
  };
}
