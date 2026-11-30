import type { ChessState } from '../../chess/state.js';
import { HISTORY_STEPS } from './encoding.js';

// chess.js writes an en passant square only when a capture is legal, lc0 whenever an enemy pawn attacks the square,
// so the two differ only when that pawn is pinned

/** Every position from startFen to the current one, oldest first */
export function positionFens(state: ChessState): readonly string[] {
  return state.recentFens(state.ply + 1);
}

// The tail of positionFens that encodeClassical112 reads: the last 8 positions, and before them the positions back to the
// last capture or pawn move, where the repetition search stops; encoding it gives the same planes as the full list
export function lc0HistoryFens(state: ChessState): readonly string[] {
  const recent = state.recentFens(HISTORY_STEPS);
  const rule50 = Number(recent[0]!.split(' ')[4]);
  return rule50 === 0 ? recent : state.recentFens(HISTORY_STEPS + rule50);
}
