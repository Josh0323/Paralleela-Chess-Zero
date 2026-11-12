import { describe, expect, it } from 'vitest';

import { ChessState, LC0_INPUT_SIZE, encodeClassical112, lc0RepetitionCounts, positionFens } from '../../../src/index.js';
import { playAll } from '../../helpers/assertions.js';

const encode = (state: ChessState): Float32Array => encodeClassical112(positionFens(state));
const plane = (planes: Float32Array, index: number): number[] => Array.from(planes.subarray(index * 64, (index + 1) * 64));
const squaresOf = (planes: Float32Array, index: number): number[] =>
  plane(planes, index).flatMap((value, square) => (value === 0 ? [] : [square]));
const constant = (planes: Float32Array, index: number): number | undefined => {
  const values = new Set(plane(planes, index));
  return values.size === 1 ? [...values][0] : undefined;
};
const RANK_2 = [8, 9, 10, 11, 12, 13, 14, 15];

describe('encodeClassical112', () => {
  it('encodes the start position with no padded history', () => {
    const planes = encode(ChessState.initial());
    expect(planes).toHaveLength(LC0_INPUT_SIZE);
    expect(squaresOf(planes, 0)).toEqual(RANK_2);
    expect(squaresOf(planes, 6)).toEqual([48, 49, 50, 51, 52, 53, 54, 55]);
    expect(squaresOf(planes, 5)).toEqual([4]);
    for (let p = 13; p < 104; p++) expect(constant(planes, p), `plane ${p}`).toBe(0);
    expect([104, 105, 106, 107, 108, 109, 110, 111].map((p) => constant(planes, p))).toEqual([1, 1, 1, 1, 0, 0, 0, 1]);
  });

  it('mirrors every board for black and keeps "ours" as the side to move', () => {
    const planes = encode(ChessState.initial().play('e2e4'));
    // Black's pawns are "ours" and appear on rank 2 after mirroring
    expect(squaresOf(planes, 0)).toEqual(RANK_2);
    // White's e4 pawn mirrors to e5 (square 36); one step back it stood on e2, mirrored to e7 (square 52)
    expect(squaresOf(planes, 6)).toContain(36);
    expect(squaresOf(planes, 13 + 6)).toContain(52);
    expect(constant(planes, 108)).toBe(1);
  });

  it('writes the raw fifty-move counter', () => {
    const planes = encode(ChessState.fromFen('8/8/4k3/8/2R5/4K3/8/5r2 w - - 87 120'));
    expect(constant(planes, 109)).toBe(87);
  });

  it('pads missing history with the start FEN unless it is exactly the standard start', () => {
    const fromFen = encode(ChessState.fromFen('r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4'));
    for (let step = 1; step < 8; step++) {
      expect(plane(fromFen, step * 13), `step ${step}`).toEqual(plane(fromFen, 0));
    }
    const noCastling = encode(ChessState.fromFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1'));
    expect(squaresOf(noCastling, 7 * 13)).toEqual(RANK_2);
  });

  it('takes back the double pawn push in padded copies of a start FEN with an en passant square', () => {
    const planes = encode(ChessState.fromFen('rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3'));
    // Their d-pawn is on d5 (square 35) now and back on d7 (square 51) in the padding
    expect(squaresOf(planes, 6)).toContain(35);
    expect(squaresOf(planes, 13 + 6)).toContain(51);
    expect(squaresOf(planes, 13 + 6)).not.toContain(35);
  });

  it('sets the repetition plane for positions that occurred before', () => {
    const state = playAll(ChessState.initial(), ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3']);
    expect(lc0RepetitionCounts(positionFens(state))).toEqual([0, 0, 0, 0, 1, 1]);
    const planes = encode(state);
    expect([0, 1, 2].map((step) => constant(planes, step * 13 + 12))).toEqual([1, 1, 0]);
  });

  it('packs a second position at an offset without touching the first', () => {
    const batch = new Float32Array(2 * LC0_INPUT_SIZE);
    encodeClassical112(positionFens(ChessState.initial()), batch, 0);
    encodeClassical112(positionFens(ChessState.initial().play('e2e4')), batch, LC0_INPUT_SIZE);
    expect(batch.subarray(0, LC0_INPUT_SIZE)).toEqual(encode(ChessState.initial()));
    expect(batch.subarray(LC0_INPUT_SIZE)).toEqual(encode(ChessState.initial().play('e2e4')));
  });
});
