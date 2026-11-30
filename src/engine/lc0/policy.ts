// The policy head names moves from the side to move's point of view, with castling as king-takes-rook,
// so black moves are mirrored vertically and castling is rewritten before the table lookup

import type { LegalMove } from '../../chess/move.js';
import type { Color, Square } from '../../chess/types.js';
import { Lc0Error } from './errors.js';
import { LC0_POLICY_MOVES } from './policy-table.js';

export const LC0_POLICY_SIZE = 1858;

const INDEX_BY_MOVE: ReadonlyMap<string, number> = new Map(LC0_POLICY_MOVES.map((move, index) => [move, index]));

function mirrorRank(square: Square): string {
  return square.charAt(0) + String(9 - Number(square.charAt(1)));
}

// Castling uses the rook's square (e1g1 → e1h1); getting it wrong would not fail loudly, since e1g1 is also a table entry
// A knight promotion uses the plain move's entry, so b7b8n and b7b8 share one
export function lc0PolicyIndex(move: Pick<LegalMove, 'from' | 'to' | 'promotion' | 'castling'>, sideToMove: Color): number {
  let from: string = move.from;
  let to: string =
    move.castling === null ? move.to : (move.castling === 'kingside' ? 'h' : 'a') + move.from.charAt(1);
  if (sideToMove === 'b') {
    from = mirrorRank(from as Square);
    to = mirrorRank(to as Square);
  }
  const suffix = move.promotion === undefined || move.promotion === 'n' ? '' : move.promotion;
  const index = INDEX_BY_MOVE.get(from + to + suffix);
  if (index === undefined) {
    throw new Lc0Error('unmapped-move', `Move ${move.from}${move.to}${move.promotion ?? ''} has no lc0 policy index`);
  }
  return index;
}
