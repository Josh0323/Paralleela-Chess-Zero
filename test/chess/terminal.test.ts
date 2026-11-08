/**
 * Terminal-state classification
 *
 * Invariant checked: status() reports a game end exactly when chess.js isGameOver() does, with explicit reasons
 * chess.js ends the game on threefold repetition and the fifty-move rule without any claim
 * Under FIDE (2023) Articles 9.2 and 9.3 those are draws only upon a correct claim
 * These tests pin the chess.js semantics so that the Stage 2 terminal policy can be chosen deliberately
 */

import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import { ChessState, DRAW_REASON_FIDE } from '../../src/index.js';
import { playAll } from '../helpers/assertions.js';

describe('checkmate', () => {
  it("detects fool's mate with black as the winner and no legal moves", () => {
    const state = playAll(ChessState.initial(), ['f2f3', 'e7e5', 'g2g4', 'd8h4']);
    expect(state.status()).toEqual({ kind: 'checkmate', winner: 'b' });
    expect(state.isTerminal()).toBe(true);
    expect(state.inCheck()).toBe(true);
    expect(state.legalMoves()).toHaveLength(0);
  });

  it('detects a back-rank mate loaded from FEN with white as the winner', () => {
    const state = ChessState.fromFen('R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1');
    expect(state.status()).toEqual({ kind: 'checkmate', winner: 'w' });
  });

  // FIDE Article 5.1.1 ends the game immediately at checkmate, and Article 9.6.2 gives checkmate precedence over the 75-move rule
  // chess.js isDraw() is also true here, so a classifier that tested draws first would misreport a won game
  it('classifies a mate delivered on the hundredth half-move as checkmate rather than a fifty-move draw', () => {
    const state = ChessState.fromFen('7k/8/6K1/8/8/8/8/R7 w - - 99 80').play('a1a8');
    expect(state.status()).toEqual({ kind: 'checkmate', winner: 'w' });
    const library = new Chess(state.fen());
    expect(library.isDraw()).toBe(true);
    expect(library.isCheckmate()).toBe(true);
  });
});

describe('stalemate', () => {
  it('detects stalemate when the side to move has no legal move and is not in check', () => {
    const state = ChessState.fromFen('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
    expect(state.inCheck()).toBe(false);
    expect(state.legalMoves()).toHaveLength(0);
    expect(state.status()).toEqual({ kind: 'draw', reasons: ['stalemate'] });
  });

  it('reaches stalemate through a move', () => {
    const state = ChessState.fromFen('7k/8/6K1/8/8/8/8/5Q2 w - - 0 1').play('f1f7');
    expect(state.status()).toEqual({ kind: 'draw', reasons: ['stalemate'] });
  });
});

describe('fifty-move rule as modeled by chess.js', () => {
  it('is not triggered at 99 half-moves', () => {
    expect(ChessState.fromFen('4k3/8/8/8/8/8/8/R3K3 w - - 99 80').status()).toEqual({ kind: 'ongoing' });
  });

  it('ends the game after a quiet move reaches 100 half-moves, with no claim modeled', () => {
    const state = ChessState.fromFen('4k3/8/8/8/8/8/8/R3K3 w - - 99 80').play('a1a2');
    expect(state.fen()).toBe('4k3/8/8/8/8/8/R7/4K3 b - - 100 80');
    expect(state.status()).toEqual({ kind: 'draw', reasons: ['fifty-move-rule'] });
    expect(DRAW_REASON_FIDE['fifty-move-rule']).toEqual({ article: '9.3', adjudication: 'claim' });
  });

  it('is reset by a pawn move on the hundredth half-move', () => {
    const state = ChessState.fromFen('4k3/8/8/8/8/8/4P3/R3K3 w - - 99 80').play('e2e4');
    expect(state.status()).toEqual({ kind: 'ongoing' });
  });

  it('is reset by a capture on the hundredth half-move', () => {
    const state = ChessState.fromFen('4k3/8/8/8/8/8/r7/R3K3 w - - 99 80').play('a1a2');
    expect(state.fen()).toBe('4k3/8/8/8/8/8/R7/4K3 b - - 0 80');
    expect(state.status()).toEqual({ kind: 'ongoing' });
  });

  it('treats a loaded halfmove clock of 100 as already drawn', () => {
    expect(ChessState.fromFen('4k3/8/8/8/8/8/8/R3K3 w - - 100 80').status()).toEqual({
      kind: 'draw',
      reasons: ['fifty-move-rule'],
    });
  });

  it('still permits moves after the draw because chess.js keeps generating them', () => {
    const drawn = ChessState.fromFen('4k3/8/8/8/8/8/8/R3K3 w - - 100 80');
    expect(drawn.legalMoves().length).toBeGreaterThan(0);
    expect(drawn.play('a1a2').status().kind).toBe('draw');
  });
});

describe('threefold repetition', () => {
  const knightShuffle = ['g1f3', 'g8f6', 'f3g1', 'f6g8'];

  // The start position occurs at ply 0, 4, and 8, which is its third occurrence
  it('ends the game on the third occurrence and not before', () => {
    const second = playAll(ChessState.initial(), knightShuffle);
    expect(second.status()).toEqual({ kind: 'ongoing' });
    const third = playAll(second, knightShuffle);
    expect(third.fen()).toBe(ChessState.initial().fen().replace(' 0 1', ' 8 5'));
    expect(third.status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
    expect(DRAW_REASON_FIDE['threefold-repetition']).toEqual({ article: '9.2', adjudication: 'claim' });
  });

  it('counts a position reached by a different move order as the same position', () => {
    // The start position recurs at ply 4 through the queenside knights and again at ply 8 through the kingside knights
    const state = playAll(ChessState.initial(), ['b1c3', 'b8c6', 'c3b1', 'c6b8', ...knightShuffle]);
    expect(state.status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });

  // FIDE Article 9.2.3.2 says positions differ when castling rights differ, even with identical placement
  it('does not count positions with identical placement but different castling rights as repetitions', () => {
    const lostRights = playAll(ChessState.initial(), ['g1f3', 'g8f6', 'h1g1', 'h8g8', 'g1h1', 'g8h8']);
    expect(lostRights.fen()).toBe('rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w Qq - 6 4');
    const shuffle = ['f3g1', 'f6g8', 'g1f3', 'g8f6'];
    const secondWithoutRights = playAll(lostRights, shuffle);
    expect(secondWithoutRights.status()).toEqual({ kind: 'ongoing' });
    const thirdWithoutRights = playAll(secondWithoutRights, shuffle);
    expect(thirdWithoutRights.status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });
});

describe('insufficient material as modeled by chess.js', () => {
  const insufficient = [
    { fen: '8/8/8/4k3/8/8/8/4K3 w - - 0 1', name: 'king versus king' },
    { fen: '8/8/8/4k3/8/8/8/2B1K3 w - - 0 1', name: 'king and bishop versus king' },
    { fen: '8/8/8/4k3/8/8/8/1N2K3 w - - 0 1', name: 'king and knight versus king' },
    { fen: '5b2/8/8/4k3/8/8/8/2B1K3 w - - 0 1', name: 'bishops on same-colored squares (c1 and f8 are both dark)' },
  ];
  for (const { fen, name } of insufficient) {
    it(`reports ${name} as drawn`, () => {
      expect(ChessState.fromFen(fen).status()).toEqual({ kind: 'draw', reasons: ['insufficient-material'] });
    });
  }

  // These positions still allow a checkmate with cooperative play, so they are not dead positions under FIDE Article 5.2.2
  const sufficient = [
    { fen: '2b5/8/8/4k3/8/8/8/2B1K3 w - - 0 1', name: 'bishops on opposite-colored squares (c1 dark, c8 light)' },
    { fen: '8/8/8/4k3/8/8/8/1NN1K3 w - - 0 1', name: 'two knights versus king' },
    { fen: '8/8/8/4k3/8/8/4P3/4K3 w - - 0 1', name: 'king and pawn versus king' },
  ];
  for (const { fen, name } of sufficient) {
    it(`does not report ${name} as drawn`, () => {
      expect(ChessState.fromFen(fen).status()).toEqual({ kind: 'ongoing' });
    });
  }

  it('reaches insufficient material through a capture', () => {
    const state = ChessState.fromFen('8/8/8/4k3/8/8/4r3/4K3 w - - 0 1').play('e1e2');
    expect(state.status()).toEqual({ kind: 'draw', reasons: ['insufficient-material'] });
  });
});

describe('nonterminal positions', () => {
  const positions = [
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
    'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
    '4k3/8/8/8/8/8/4r3/R3K2R w KQ - 0 1',
  ];
  for (const fen of positions) {
    it(`reports ${fen} as ongoing with legal moves`, () => {
      const state = ChessState.fromFen(fen);
      expect(state.status()).toEqual({ kind: 'ongoing' });
      expect(state.isTerminal()).toBe(false);
      expect(state.legalMoves().length).toBeGreaterThan(0);
    });
  }
});
