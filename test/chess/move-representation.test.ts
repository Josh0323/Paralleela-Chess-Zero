/**
 * Move identifiers, parsing, ordering, and conversion to and from chess.js
 *
 * Search edges will be keyed by MoveId, and the future policy-index mapping will consume MoveSpec
 * An identifier that changed between runs or collided between moves would silently corrupt N(s,a) and P(s,a)
 */

import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import { ChessState, compareMoveIds, formatMoveId, parseMoveId, toMoveId, type MoveId, type MoveSpec } from '../../src/index.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';
import { expectAdapterError } from '../helpers/assertions.js';

describe('parseMoveId and formatMoveId', () => {
  it('parses plain and promotion moves into frozen specs', () => {
    expect(parseMoveId('e2e4')).toEqual({ from: 'e2', to: 'e4' });
    expect(parseMoveId('e7e8q')).toEqual({ from: 'e7', to: 'e8', promotion: 'q' });
    expect(parseMoveId('a2a1n')).toEqual({ from: 'a2', to: 'a1', promotion: 'n' });
    expect(Object.isFrozen(parseMoveId('e2e4'))).toBe(true);
    // A plain move has no promotion key at all, which keeps structural equality and JSON output unambiguous
    expect('promotion' in parseMoveId('e2e4')).toBe(false);
  });

  it('round-trips every identifier through parse and format', () => {
    for (const id of ['e2e4', 'e1g1', 'e8c8', 'e5d6', 'b7a8r', 'h2h1b']) {
      expect(formatMoveId(parseMoveId(id))).toBe(id);
    }
  });

  const malformed: readonly [string, string][] = [
    ['', 'empty string'],
    ['e2', 'missing destination'],
    ['e2e4 ', 'trailing whitespace'],
    ['E2E4', 'uppercase squares'],
    ['e7e8Q', 'uppercase promotion piece'],
    ['e7e8k', 'king promotion'],
    ['e7e8p', 'pawn promotion'],
    ['e2e2', 'identical squares'],
    ['i2i4', 'file outside a-h'],
    ['e0e1', 'rank outside 1-8'],
    ['0000', 'UCI null move'],
    ['e2-e4', 'separator character'],
    ['Nf3', 'SAN instead of UCI'],
    ['e2e4q', 'promotion suffix on a non-back-rank destination'],
  ];
  for (const [text, why] of malformed) {
    it(`rejects ${JSON.stringify(text)} (${why})`, () => {
      expectAdapterError(() => parseMoveId(text), 'malformed-move');
    });
  }

  it('rejects structurally invalid MoveSpec objects from untyped callers', () => {
    const bad: readonly unknown[] = [
      { from: 'z9', to: 'e4' },
      { from: 'e7', to: 'e8', promotion: 'k' },
      { from: 'e7', to: 'e8', promotion: 'Q' },
      { from: 'e2', to: 'e4', promotion: 'q' },
      { from: 'e2' },
      null,
      42,
    ];
    for (const value of bad) {
      expectAdapterError(() => toMoveId(value as MoveSpec), 'malformed-move');
    }
  });

  it('rejects malformed input at play() with malformed-move rather than illegal-move', () => {
    expectAdapterError(() => ChessState.initial().play('e2-e4'), 'malformed-move');
  });
});

describe('promotion identifiers', () => {
  it('gives each promotion choice a distinct identifier with a fixed code-unit order', () => {
    const ids = (['q', 'r', 'b', 'n'] as const).map((promotion) => formatMoveId({ from: 'e7', to: 'e8', promotion }));
    expect(new Set(ids).size).toBe(4);
    expect([...ids].sort(compareMoveIds)).toEqual(['e7e8b', 'e7e8n', 'e7e8q', 'e7e8r']);
  });
});

describe('deterministic legal-move enumeration', () => {
  for (const position of PERFT_POSITIONS) {
    it(`${position.name} lists moves in sorted order, identically across independent constructions`, () => {
      const first = ChessState.fromFen(position.fen).legalMoveIds();
      const second = ChessState.fromFen(position.fen).legalMoveIds();
      expect(first).toEqual(second);
      expect([...first].sort(compareMoveIds)).toEqual(first);
      expect(new Set(first).size).toBe(first.length);
    });
  }

  it('orders by code units rather than locale collation', () => {
    const ids = ['b1a3', 'a7a8r', 'a7a8b', 'h2h3', 'a2a3'] as MoveId[];
    expect([...ids].sort(compareMoveIds)).toEqual(['a2a3', 'a7a8b', 'a7a8r', 'b1a3', 'h2h3']);
  });
});

describe('conversion between the adapter and chess.js', () => {
  // This checks faithful conversion only, so it is not independent validation of move legality
  // Independent validation of legality comes from the CPW perft counts in perft.test.ts
  for (const position of PERFT_POSITIONS) {
    it(`${position.name} matches chess.js move set, flags, and successor FENs exactly`, () => {
      const state = ChessState.fromFen(position.fen);
      const library = new Chess(position.fen).moves({ verbose: true });
      expect(state.legalMoveIds()).toEqual(library.map((move) => move.lan).sort());

      for (const raw of library) {
        const move = state.findLegalMove(raw.lan);
        expect(move).toBeDefined();
        expect(move).toMatchObject({ from: raw.from, to: raw.to, san: raw.san, color: raw.color, piece: raw.piece });
        expect(move?.promotion).toBe(raw.promotion);
        expect(move?.captured).toBe(raw.captured);
        expect(move?.isEnPassant).toBe(raw.isEnPassant());
        expect(move?.isCapture).toBe(raw.isCapture() || raw.isEnPassant());
        expect(move?.castling !== null).toBe(raw.isKingsideCastle() || raw.isQueensideCastle());
        expect(move?.isDoublePawnPush).toBe(raw.isBigPawn());
        expect(state.play(raw.lan).fen()).toBe(raw.after);
      }
    });
  }

  it('accepts a LegalMove, a MoveSpec, and a UCI string as equivalent play() inputs', () => {
    const state = ChessState.initial();
    const legal = state.findLegalMove('g1f3');
    expect(legal).toBeDefined();
    const viaLegal = state.play(legal!);
    const viaSpec = state.play({ from: 'g1', to: 'f3' });
    const viaString = state.play('g1f3');
    expect(viaLegal.fen()).toBe(viaString.fen());
    expect(viaSpec.fen()).toBe(viaString.fen());
    expect(viaLegal.history()).toEqual(['g1f3']);
  });

  it('identifies castling by the king move and en passant by the pawn move', () => {
    const kiwipete = ChessState.fromFen('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1');
    expect(kiwipete.findLegalMove('e1g1')?.castling).toBe('kingside');
    expect(kiwipete.findLegalMove('e1c1')?.castling).toBe('queenside');
    // Chess960-style king-captures-rook notation is a different, unsupported spelling of the same move
    expect(kiwipete.findLegalMove('e1h1')).toBeUndefined();
    const epPosition = ChessState.fromFen('rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3');
    expect(epPosition.findLegalMove('e5f6')?.isEnPassant).toBe(true);
  });
});
