/**
 * Starting position and representative successor positions
 *
 * Expected FENs were derived by hand from the six FEN field definitions, not from running the implementation
 * One chess.js-specific convention applies, which is documented in its README
 * It omits the en passant square unless an en passant capture is legal, so 1. e4 yields '-' rather than 'e3'
 */

import { describe, expect, it } from 'vitest';

import { ChessState, STANDARD_START_FEN } from '../../src/index.js';
import { playAll } from '../helpers/assertions.js';

describe('standard starting position', () => {
  const start = ChessState.initial();

  it('uses the standard initial FEN with empty history', () => {
    expect(start.fen()).toBe(STANDARD_START_FEN);
    expect(start.startFen).toBe(STANDARD_START_FEN);
    expect(start.ply).toBe(0);
    expect(start.history()).toEqual([]);
  });

  it('has white to move and is not in check or terminal', () => {
    expect(start.sideToMove).toBe('w');
    expect(start.inCheck()).toBe(false);
    expect(start.status()).toEqual({ kind: 'ongoing' });
  });

  // The explicit list catches both missing moves and ordering regressions in a single assertion
  it('has exactly the 20 expected legal moves in code-unit order', () => {
    expect(start.legalMoveIds()).toEqual([
      'a2a3', 'a2a4', 'b1a3', 'b1c3', 'b2b3', 'b2b4', 'c2c3', 'c2c4', 'd2d3', 'd2d4',
      'e2e3', 'e2e4', 'f2f3', 'f2f4', 'g1f3', 'g1h3', 'g2g3', 'g2g4', 'h2h3', 'h2h4',
    ]);
    expect(start.legalMoves().every((move) => move.color === 'w')).toBe(true);
  });

  it('matches ChessState.fromFen of the standard FEN', () => {
    const fromFen = ChessState.fromFen(STANDARD_START_FEN);
    expect(fromFen.fen()).toBe(start.fen());
    expect(fromFen.legalMoveIds()).toEqual(start.legalMoveIds());
  });
});

describe('representative opening successors', () => {
  const cases: readonly { moves: readonly string[]; fen: string; note: string }[] = [
    {
      moves: ['e2e4'],
      fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
      note: 'double pawn push with no en passant capture available',
    },
    {
      moves: ['e2e4', 'c7c5', 'g1f3'],
      fen: 'rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
      note: 'knight move increments the halfmove clock and black move increments the fullmove number',
    },
    {
      moves: ['d2d4', 'd7d5', 'c2c4', 'e7e6', 'b1c3', 'g8f6'],
      fen: 'rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4',
      note: 'two knight moves after the last pawn move leave the halfmove clock at 2',
    },
  ];

  for (const { moves, fen, note } of cases) {
    it(`${moves.join(' ')} yields the expected FEN (${note})`, () => {
      const state = playAll(ChessState.initial(), moves);
      expect(state.fen()).toBe(fen);
      expect(state.history()).toEqual(moves);
      expect(state.ply).toBe(moves.length);
      expect(state.sideToMove).toBe(moves.length % 2 === 0 ? 'w' : 'b');
    });
  }

  it('generates moves only for black after a white move', () => {
    const afterE4 = ChessState.initial().play('e2e4');
    expect(afterE4.legalMoves()).toHaveLength(20);
    expect(afterE4.legalMoves().every((move) => move.color === 'b')).toBe(true);
  });
});
