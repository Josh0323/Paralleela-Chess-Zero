/**
 * Branch isolation, history preservation, serialization, and FEN validation
 *
 * The search will expand many children from one parent, so any shared mutable state would corrupt sibling statistics
 * Repetition-sensitive history must survive every supported copy, and FEN loading must not invent history
 */

import { describe, expect, it } from 'vitest';

import { ChessState, type ChessStateSnapshot } from '../../src/index.js';
import { expectAdapterError, playAll } from '../helpers/assertions.js';

describe('branch isolation', () => {
  it('keeps two successors of the same parent independent', () => {
    const parent = ChessState.initial();
    const parentFen = parent.fen();
    const e4 = parent.play('e2e4');
    const d4 = parent.play('d2d4');

    expect(e4.history()).toEqual(['e2e4']);
    expect(d4.history()).toEqual(['d2d4']);
    expect(e4.fen()).not.toBe(d4.fen());

    // Deepening one branch must leave the parent and the sibling exactly as they were
    const deep = playAll(e4, ['e7e5', 'g1f3', 'b8c6']);
    expect(deep.ply).toBe(4);
    expect(e4.history()).toEqual(['e2e4']);
    expect(d4.fen()).toBe('rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1');
    expect(parent.fen()).toBe(parentFen);
    expect(parent.ply).toBe(0);
    expect(parent.legalMoves()).toHaveLength(20);
  });

  it('does not let cached legal moves of the parent change after children are created', () => {
    const parent = ChessState.initial();
    const before = parent.legalMoveIds();
    for (const move of parent.legalMoves()) parent.play(move);
    expect(parent.legalMoveIds()).toEqual(before);
    expect(parent.legalMoves()).toBe(parent.legalMoves());
  });

  // Freezing turns accidental writes into TypeErrors under ES module strict mode instead of silent corruption
  it('exposes only frozen state, history, and move objects', () => {
    const state = ChessState.initial().play('e2e4');
    expect(Object.isFrozen(state)).toBe(true);
    expect(Object.isFrozen(state.history())).toBe(true);
    expect(Object.isFrozen(state.legalMoves())).toBe(true);
    expect(state.legalMoves().every((move) => Object.isFrozen(move))).toBe(true);
    expect(() => (state.history() as unknown as string[]).push('e7e5')).toThrow(TypeError);
    expect(() => {
      (state as unknown as { startFen: string }).startFen = 'tampered';
    }).toThrow(TypeError);
    expect(state.history()).toEqual(['e2e4']);
  });

  it('does not expose the underlying chess.js instance as an enumerable or named property', () => {
    const state = ChessState.initial();
    expect(Object.keys(state)).toEqual(['startFen']);
    expect('game' in state).toBe(false);
  });
});

describe('history preservation and serialization', () => {
  const shuffle = ['g1f3', 'g8f6', 'f3g1', 'f6g8'];

  it('preserves repetition history through snapshot and JSON round trips', () => {
    const twice = playAll(ChessState.initial(), shuffle);
    const json: ChessStateSnapshot = JSON.parse(JSON.stringify(twice));
    expect(json).toEqual({ startFen: twice.startFen, moves: shuffle });

    const restored = ChessState.fromSnapshot(json);
    expect(restored.fen()).toBe(twice.fen());
    expect(restored.history()).toEqual(twice.history());
    expect(playAll(restored, shuffle).status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });

  // The start position has already occurred twice, but a FEN copy cannot know that
  it('does not reconstruct prior history when a FEN is loaded', () => {
    const twice = playAll(ChessState.initial(), shuffle);
    const fenCopy = ChessState.fromFen(twice.fen());
    expect(fenCopy.ply).toBe(0);
    expect(fenCopy.history()).toEqual([]);
    expect(playAll(fenCopy, shuffle).status()).toEqual({ kind: 'ongoing' });
    expect(playAll(twice, shuffle).status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });

  it('produces equivalent observable positions from transposed move orders while keeping distinct histories', () => {
    const a = playAll(ChessState.initial(), ['g1f3', 'b8c6', 'b1c3', 'g8f6']);
    const b = playAll(ChessState.initial(), ['b1c3', 'g8f6', 'g1f3', 'b8c6']);
    expect(a.fen()).toBe(b.fen());
    expect(a.legalMoveIds()).toEqual(b.legalMoveIds());
    expect(a.status()).toEqual(b.status());
    expect(a.history()).not.toEqual(b.history());
  });

  it('describes the state as plain JSON-safe data', () => {
    const state = ChessState.initial().play('e2e4');
    const description = state.describe();
    expect(JSON.parse(JSON.stringify(description))).toEqual({
      fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
      startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
      sideToMove: 'b',
      ply: 1,
      history: ['e2e4'],
      inCheck: false,
      status: { kind: 'ongoing' },
      legalMoves: [...state.legalMoveIds()],
    });
  });

  const invalidSnapshots: readonly { name: string; value: unknown }[] = [
    { name: 'null', value: null },
    { name: 'missing moves', value: { startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1' } },
    { name: 'invalid start FEN', value: { startFen: 'not a fen', moves: [] } },
    { name: 'malformed move', value: { startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', moves: ['e2-e4'] } },
    { name: 'illegal move', value: { startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', moves: ['e2e4', 'e2e4'] } },
    { name: 'spurious promotion suffix', value: { startFen: '4k3/R7/8/8/8/8/8/4K3 w - - 0 1', moves: ['a7a8q'] } },
  ];
  for (const { name, value } of invalidSnapshots) {
    it(`rejects a snapshot with ${name}`, () => {
      expectAdapterError(() => ChessState.fromSnapshot(value as ChessStateSnapshot), 'invalid-snapshot');
    });
  }
});

describe('FEN validation and normalization', () => {
  const invalidFens: readonly { name: string; fen: string }[] = [
    { name: 'garbage text', fen: 'hello' },
    { name: 'omitted counters that chess.js would silently default', fen: '4k3/8/8/8/8/8/8/4K3 w - -' },
    { name: 'double spaces between fields', fen: '4k3/8/8/8/8/8/8/4K3  w - - 0 1' },
    { name: 'a missing king', fen: '8/8/8/8/8/8/8/4K3 w - - 0 1' },
    { name: 'pawns on the first rank', fen: '4k3/8/8/8/8/8/8/P3K3 w - - 0 1' },
    { name: 'a castling right without the rook', fen: '4k3/8/8/8/8/8/8/4K3 w K - 0 1' },
    { name: 'a castling right with the king off its home square', fen: '4k3/8/8/8/8/8/8/R2K3R w KQ - 0 1' },
    { name: 'the side not to move in check', fen: '4k3/4R3/8/8/8/8/8/4K3 w - - 0 1' },
  ];
  for (const { name, fen } of invalidFens) {
    it(`rejects a FEN with ${name}`, () => {
      expectAdapterError(() => ChessState.fromFen(fen), 'invalid-fen');
    });
  }

  // chess.js puts the loaded en passant field into its repetition hash verbatim
  // Without normalization, the loaded start position would never match its later recurrences
  it('normalizes an unusable en passant target so repetition counting includes the start position', () => {
    const state = ChessState.fromFen('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1');
    expect(state.startFen).toBe('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1');
    expect(state.fen()).toBe(ChessState.initial().play('e2e4').fen());
    const shuffle = ['g8f6', 'g1f3', 'f6g8', 'f3g1'];
    expect(playAll(state, shuffle).status()).toEqual({ kind: 'ongoing' });
    expect(playAll(state, [...shuffle, ...shuffle]).status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });

  it('keeps a usable en passant target in the normalized FEN', () => {
    const fen = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3';
    expect(ChessState.fromFen(fen).startFen).toBe(fen);
  });

  it('accepts castling rights that match the king and rook placement', () => {
    expect(ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1').fen()).toBe('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
  });
});
