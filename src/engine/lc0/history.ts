import { Chess } from 'chess.js';

import type { ChessState } from '../../chess/state.js';
import { Lc0Error } from './errors.js';

// Every position from startFen to the current one, oldest first, from a single replay of the history
// (calling play() once per move would replay the whole history each time)
// chess.js writes an en passant square only when a capture is legal, lc0 whenever an enemy pawn attacks the square,
// so the two differ only when that pawn is pinned
export function positionFens(state: ChessState): readonly string[] {
  const game = new Chess(state.startFen);
  const fens = [game.fen()];
  for (const id of state.history()) {
    try {
      const promotion = id.charAt(4);
      game.move(promotion === '' ? { from: id.slice(0, 2), to: id.slice(2, 4) } : { from: id.slice(0, 2), to: id.slice(2, 4), promotion });
    } catch (error) {
      throw new Lc0Error('invalid-history', `Could not replay ${id} from ${state.startFen}`, { cause: error });
    }
    fens.push(game.fen());
  }
  return fens;
}
