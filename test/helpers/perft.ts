/**
 * Test-only perft traversal over the public ChessState API
 *
 * Perft counts every leaf of the legal-move tree to a fixed depth
 * Running it through play() exercises move generation, successor construction, and history replay together
 * Draw-by-rule positions are not cut off, because perft measures move generation rather than game results
 */

import type { ChessState } from '../../src/index.js';
import type { PerftTally } from '../fixtures/perft-positions.js';

/** Counts leaf nodes, using the depth-1 legal-move count as the bulk leaf count */
export function perftNodes(state: ChessState, depth: number): number {
  if (depth === 0) return 1;
  const moves = state.legalMoves();
  if (depth === 1) return moves.length;
  let nodes = 0;
  for (const move of moves) {
    nodes += perftNodes(state.play(move), depth - 1);
  }
  return nodes;
}

/**
 * Counts leaf nodes plus the CPW move categories at the final ply
 *
 * Every leaf successor is built so that checks and checkmates can be read from the resulting position
 */
export function perftTally(state: ChessState, depth: number): PerftTally {
  const totals = { nodes: 0, captures: 0, enPassant: 0, castles: 0, promotions: 0, checks: 0, checkmates: 0 };
  const visit = (current: ChessState, remaining: number): void => {
    for (const move of current.legalMoves()) {
      const child = current.play(move);
      if (remaining > 1) {
        visit(child, remaining - 1);
        continue;
      }
      totals.nodes += 1;
      if (move.isCapture) totals.captures += 1;
      if (move.isEnPassant) totals.enPassant += 1;
      if (move.castling !== null) totals.castles += 1;
      if (move.promotion !== undefined) totals.promotions += 1;
      if (child.inCheck()) totals.checks += 1;
      if (child.status().kind === 'checkmate') totals.checkmates += 1;
    }
  };
  visit(state, depth);
  return totals;
}
