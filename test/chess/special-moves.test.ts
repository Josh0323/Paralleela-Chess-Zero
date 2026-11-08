/**
 * Castling, en passant, promotion, and illegal-move rejection
 *
 * Positions are minimal hand-built FENs so each test isolates one rule
 * Expected successor FENs were derived by hand from FIDE Laws Articles 3.7 and 3.8 and the FEN definition
 */

import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/index.js';
import { expectAdapterError, playAll } from '../helpers/assertions.js';

describe('castling', () => {
  // Both sides retain all rights with empty squares between king and rooks
  const open = 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1';

  it('white kingside castling is identified as e1g1 and moves both king and rook', () => {
    const state = ChessState.fromFen(open);
    const castle = state.findLegalMove('e1g1');
    expect(castle?.castling).toBe('kingside');
    expect(castle?.piece).toBe('k');
    expect(state.play('e1g1').fen()).toBe('r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1');
  });

  it('white queenside castling is identified as e1c1 and moves both king and rook', () => {
    const state = ChessState.fromFen(open);
    expect(state.findLegalMove('e1c1')?.castling).toBe('queenside');
    expect(state.play('e1c1').fen()).toBe('r3k2r/8/8/8/8/8/8/2KR3R b kq - 1 1');
  });

  it('black castling on both sides updates only black rights', () => {
    const state = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1');
    expect(state.play('e8g8').fen()).toBe('r4rk1/8/8/8/8/8/8/R3K2R w KQ - 1 2');
    expect(state.play('e8c8').fen()).toBe('2kr3r/8/8/8/8/8/8/R3K2R w KQ - 1 2');
  });

  // FIDE Article 3.8.2.2 forbids castling across an attacked square
  it('rejects castling through an attacked square but allows the other side', () => {
    const state = ChessState.fromFen('4k3/8/8/8/8/8/5r2/R3K2R w KQ - 0 1');
    expect(state.findLegalMove('e1g1')).toBeUndefined();
    expectAdapterError(() => state.play('e1g1'), 'illegal-move');
    expect(state.findLegalMove('e1c1')?.castling).toBe('queenside');
  });

  it('rejects castling while in check', () => {
    const state = ChessState.fromFen('4k3/8/8/8/8/8/4r3/R3K2R w KQ - 0 1');
    expect(state.inCheck()).toBe(true);
    expect(state.findLegalMove('e1g1')).toBeUndefined();
    expect(state.findLegalMove('e1c1')).toBeUndefined();
  });

  // FIDE Article 3.8.2.1 says the castling right is lost once the king has moved, even if it later returns
  it('loses castling rights permanently after the king moves and returns', () => {
    const state = playAll(ChessState.fromFen(open), ['e1f1', 'e8f8', 'f1e1', 'f8e8']);
    expect(state.fen()).toBe('r3k2r/8/8/8/8/8/8/R3K2R w - - 4 3');
    expect(state.findLegalMove('e1g1')).toBeUndefined();
    expect(state.findLegalMove('e1c1')).toBeUndefined();
  });

  it('loses only the corresponding right after a rook moves', () => {
    const state = ChessState.fromFen(open).play('h1g1');
    expect(state.fen()).toBe('r3k2r/8/8/8/8/8/8/R3K1R1 b Qkq - 1 1');
  });

  it('rejects castling when the FEN grants no rights', () => {
    const state = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1');
    expectAdapterError(() => state.play('e1g1'), 'illegal-move');
  });
});

describe('en passant', () => {
  // Reached by 1. e4 d5 2. e5 f5, so black's f-pawn has just advanced two squares next to the e5 pawn
  const afterF5 = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3';

  it('captures en passant and removes the passed pawn', () => {
    const state = ChessState.fromFen(afterF5);
    const capture = state.findLegalMove('e5f6');
    expect(capture).toMatchObject({ isEnPassant: true, isCapture: true, captured: 'p', piece: 'p' });
    expect(state.play('e5f6').fen()).toBe('rnbqkbnr/ppp1p1pp/5P2/3p4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3');
  });

  // The d-pawn advanced two squares earlier, so FIDE Article 3.7.3.2 no longer permits capturing it
  it('does not allow en passant against a pawn that did not just advance', () => {
    expect(ChessState.fromFen(afterF5).findLegalMove('e5d6')).toBeUndefined();
  });

  it('produces the same position when reached by moves instead of FEN', () => {
    const state = playAll(ChessState.initial(), ['e2e4', 'd7d5', 'e4e5', 'f7f5']);
    expect(state.fen()).toBe(afterF5);
    expect(state.findLegalMove('e5f6')?.isEnPassant).toBe(true);
  });

  it('expires after one move', () => {
    const state = playAll(ChessState.initial(), ['e2e4', 'd7d5', 'e4e5', 'f7f5', 'g1f3', 'b8c6']);
    expect(state.findLegalMove('e5f6')).toBeUndefined();
  });

  // Capturing would remove both fifth-rank pawns and expose the white king on a5 to the rook on h5
  it('rejects an en passant capture that would expose the king', () => {
    const state = ChessState.fromFen('8/8/8/K2pP2r/8/8/8/7k w - d6 0 1');
    expect(state.findLegalMove('e5d6')).toBeUndefined();
    expectAdapterError(() => state.play('e5d6'), 'illegal-move');
  });
});

describe('promotion', () => {
  // The black rook on b8 allows capture-promotions alongside push-promotions
  const promotionFen = '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1';

  it('offers all four promotion pieces for both the push and the capture', () => {
    const promotions = ChessState.fromFen(promotionFen)
      .legalMoves()
      .filter((move) => move.promotion !== undefined)
      .map((move) => move.id);
    expect(promotions).toEqual(['a7a8b', 'a7a8n', 'a7a8q', 'a7a8r', 'a7b8b', 'a7b8n', 'a7b8q', 'a7b8r']);
  });

  const pushCases = [
    { id: 'a7a8q', fen: 'Qr2k3/8/8/8/8/8/8/4K3 b - - 0 1' },
    { id: 'a7a8r', fen: 'Rr2k3/8/8/8/8/8/8/4K3 b - - 0 1' },
    { id: 'a7a8b', fen: 'Br2k3/8/8/8/8/8/8/4K3 b - - 0 1' },
    { id: 'a7a8n', fen: 'Nr2k3/8/8/8/8/8/8/4K3 b - - 0 1' },
  ] as const;
  for (const { id, fen } of pushCases) {
    it(`${id} places the chosen piece on a8`, () => {
      expect(ChessState.fromFen(promotionFen).play(id).fen()).toBe(fen);
    });
  }

  it('capture-promotion records the captured piece', () => {
    const state = ChessState.fromFen(promotionFen);
    expect(state.findLegalMove('a7b8n')).toMatchObject({ isCapture: true, captured: 'r', promotion: 'n' });
    expect(state.play('a7b8n').fen()).toBe('1N2k3/8/8/8/8/8/8/4K3 b - - 0 1');
  });

  it('black promotes toward rank 1', () => {
    const state = ChessState.fromFen('4k3/8/8/8/8/8/p7/4K3 b - - 0 1');
    expect(state.play('a2a1q').fen()).toBe('4k3/8/8/8/8/8/8/q3K3 w - - 0 2');
    expect(state.play('a2a1n').fen()).toBe('4k3/8/8/8/8/8/8/n3K3 w - - 0 2');
  });

  it('rejects a promotion move without a promotion piece', () => {
    const state = ChessState.fromFen(promotionFen);
    expect(state.findLegalMove('a7a8')).toBeUndefined();
    expectAdapterError(() => state.play('a7a8'), 'illegal-move');
    expectAdapterError(() => state.play({ from: 'a7', to: 'a8' }), 'illegal-move');
  });
});

describe('illegal move rejection', () => {
  const cases = [
    { fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', move: 'e2e5', why: 'pawn cannot advance three squares' },
    { fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', move: 'e1e2', why: 'destination occupied by own piece' },
    { fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', move: 'e7e5', why: 'moving the opponent piece' },
    { fen: '4k3/4r3/8/8/8/8/4B3/4K3 w - - 0 1', move: 'e2d3', why: 'moving an absolutely pinned bishop' },
    { fen: '4k3/8/8/8/8/8/3r4/4K3 w - - 0 1', move: 'e1d1', why: 'king stepping onto an attacked square' },
  ];
  for (const { fen, move, why } of cases) {
    it(`rejects ${move} (${why}) without changing the state`, () => {
      const state = ChessState.fromFen(fen);
      expectAdapterError(() => state.play(move), 'illegal-move');
      expect(state.fen()).toBe(fen);
    });
  }

  it('documents the chess.js behavior the adapter guards against', () => {
    // chess.js 1.4.0 object matching ignores a promotion field when the matched move is not a promotion
    // The adapter therefore validates the exact identifier before calling chess.js
    const library = new Chess('4k3/R7/8/8/8/8/8/4K3 w - - 0 1');
    expect(library.move({ from: 'a7', to: 'a8', promotion: 'q' }).lan).toBe('a7a8');
    expectAdapterError(() => ChessState.fromFen('4k3/R7/8/8/8/8/8/4K3 w - - 0 1').play('a7a8q'), 'illegal-move');
  });
});
