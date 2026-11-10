/**
 * Mapping between the adapter's legal moves and lc0's policy output indices
 *
 * Follows MoveToNNIndex with transform 0 in lc0 v0.32.1 src/neural/encoder.cc lines 588–619
 * lc0 represents moves from the side to move's point of view and castling as king-takes-rook, so this mapping
 * mirrors black moves vertically and rewrites castling before looking the move up in LC0_POLICY_MOVES
 * Canonicalizing input formats would also transform squares here; the classical format never does
 */

import type { LegalMove } from '../../chess/move.js';
import type { Color, Square } from '../../chess/types.js';
import { Lc0Error } from './errors.js';
import { LC0_POLICY_MOVES } from './policy-table.js';

/** Number of policy logits the network outputs */
export const LC0_POLICY_SIZE = 1858;

const INDEX_BY_MOVE: ReadonlyMap<string, number> = new Map(LC0_POLICY_MOVES.map((move, index) => [move, index]));

function mirrorRank(square: Square): string {
  return square.charAt(0) + String(9 - Number(square.charAt(1)));
}

/**
 * Policy output index of a legal move
 *
 * Castling uses the rook's home square as the destination: kingside e1g1 becomes e1h1 and queenside e1c1 becomes e1a1
 * A knight promotion uses the plain move's index, so b7b8n and a non-promoting b7b8 would share an entry
 * Getting castling wrong does not fail loudly, because e1g1 is also a valid table entry (an ordinary king move)
 *
 * @param move - A legal move from ChessState.legalMoves()
 * @param sideToMove - Color of the player making the move
 * @returns Index in [0, LC0_POLICY_SIZE)
 * @throws Lc0Error with code 'unmapped-move' when the move has no table entry
 */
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
