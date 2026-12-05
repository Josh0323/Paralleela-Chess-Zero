import { hash32, type Evaluator } from '../../src/index.js';

function hashString(text: string, seed: number): number {
  let h = hash32(seed >>> 0);
  for (let i = 0; i < text.length; i++) h = hash32((h ^ text.charCodeAt(i)) >>> 0);
  return h;
}

// Deterministic, non-uniform priors and WDL hashed from the move path
export function hashEvaluator(seed: number): Evaluator {
  return {
    async evaluate(states) {
      return states.map((state) => {
        const path = state.history().join(' ');
        const legal = state.legalMoveIds();
        const weights = legal.map((move) => 1 + (hashString(`${path}|${move}`, seed) % 1000));
        const sum = weights.reduce((total, x) => total + x, 0);
        const priors = weights.map((x) => x / sum);
        const h = hashString(path, seed ^ 0x5bd1e995);
        const w = (h & 0xff) / 256;
        const l = Math.min(((h >>> 8) & 0xff) / 256, 1 - w);
        return { priors: new Map(legal.map((move, i) => [move, priors[i]!])), wdl: { w, d: 1 - w - l, l } };
      });
    },
    async dispose() {},
  };
}
