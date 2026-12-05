import { ChessState, hash32, type Evaluator } from '../src/index.js';

export function playAll(state: ChessState, moves: readonly string[]): ChessState {
  return moves.reduce((current, move) => current.play(move), state);
}

function hashString(text: string, seed: number): number {
  let h = hash32(seed >>> 0);
  for (let i = 0; i < text.length; i++) h = hash32((h ^ text.charCodeAt(i)) >>> 0);
  return h;
}

// Deterministic, non-uniform priors and WDL hashed from the move path; w and l are multiples of 1/256, exact in f32
export function hashEvaluator(seed: number): Evaluator<ChessState> {
  return {
    async evaluate(states) {
      return states.map((state) => {
        const path = state.history().join(' ');
        const legal = state.legalMoveIds();
        const weights = legal.map((move) => 1 + (hashString(`${path}|${move}`, seed) % 1000));
        const sum = weights.reduce((total, x) => total + x, 0);
        const h = hashString(path, seed ^ 0x5bd1e995);
        const w = (h & 0xff) / 256;
        const l = Math.min(((h >>> 8) & 0xff) / 256, 1 - w);
        return { priors: new Map(legal.map((move, i) => [move, weights[i]! / sum])), wdl: { w, d: 1 - w - l, l } };
      });
    },
    async dispose() {},
  };
}

// Uniform priors and an even value
export const uniformEvaluator: Evaluator = {
  async evaluate(states) {
    return states.map((state) => {
      const ids = state.legalMoveIds();
      return { priors: new Map(ids.map((id) => [id, 1 / ids.length])), wdl: { w: 0.5, d: 0, l: 0.5 } };
    });
  },
  async dispose() {},
};

export const START = ChessState.initial();
export const FOOLS_MATE = ['f2f3', 'e7e5', 'g2g4', 'd8h4'] as const;
// White mates with f1f8
export const MATE_IN_ONE_FEN = '7k/8/6K1/8/8/8/8/5Q2 w - - 0 1';
// Every quiet white move draws by the fifty-move rule
export const FIFTY_MOVE_FEN = '7k/8/6K1/8/8/8/8/R7 w - - 99 80';
// The only legal move is a1b2
export const ONLY_MOVE_FEN = '7k/8/8/8/8/8/1q6/K7 w - - 0 1';
