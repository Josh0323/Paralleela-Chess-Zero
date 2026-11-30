import type { ChessState, Evaluation, Evaluator } from '../../src/index.js';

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
