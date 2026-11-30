// A position on the GPU: 16 u32 words, written and read identically by the WGSL kernels
//   0–7   board, 8 squares per word, 4 bits per square (square s in word s >> 3 at bit 4 · (s & 7))
//   8     bit 0 black to move, bits 1–4 castling, bits 8–14 en passant square (64 = none), bits 16–31 halfmove clock
//   9     fullmove number
//   10–11 Zobrist hash, low and high halves
//   12    index of the parent position in the caller's buffer, or NONE
//   13    move key that led here, or NONE
//   14–15 zero

import { BLACK, NO_SQUARE, createPosition, type Position } from '../../chess/mailbox/position.js';

export const POSITION_WORDS = 16;
export const NONE = 0xffffffff;

/** The most legal moves in any chess position */
export const MAX_MOVES = 218;
// Per position in the move-list buffer: [count, flags, keys…], keys ascending; flags bit 0 in check, bit 1 en passant capture legal
export const MOVE_LIST_WORDS = 2 + MAX_MOVES;
export const MOVE_FLAG_IN_CHECK = 1;
export const MOVE_FLAG_EP_LEGAL = 2;

export const FIELD = Object.freeze({ flags: 8, fullmoves: 9, hashLo: 10, hashHi: 11, parent: 12, move: 13 });

export function packPosition(position: Position, out: Uint32Array, offset: number, parent = NONE, move = NONE): void {
  for (let word = 0; word < 8; word++) {
    let packed = 0;
    for (let i = 0; i < 8; i++) packed |= position.board[word * 8 + i]! << (4 * i);
    out[offset + word] = packed >>> 0;
  }
  const ep = position.ep === NO_SQUARE ? 64 : position.ep;
  out[offset + FIELD.flags] = ((position.turn === BLACK ? 1 : 0) | (position.castling << 1) | (ep << 8) | (position.halfmoves << 16)) >>> 0;
  out[offset + FIELD.fullmoves] = position.fullmoves;
  out[offset + FIELD.hashLo] = position.hashLo;
  out[offset + FIELD.hashHi] = position.hashHi;
  out[offset + FIELD.parent] = parent;
  out[offset + FIELD.move] = move;
  out[offset + 14] = 0;
  out[offset + 15] = 0;
}

// Recomputes the hash from the fields, so a GPU-written hash can be checked against it
export function unpackPosition(words: Uint32Array, offset: number): Position {
  const board = new Uint8Array(64);
  for (let sq = 0; sq < 64; sq++) board[sq] = (words[offset + (sq >> 3)]! >>> (4 * (sq & 7))) & 15;
  const flags = words[offset + FIELD.flags]!;
  const ep = (flags >>> 8) & 127;
  return createPosition(board, flags & 1 ? BLACK : 0, (flags >>> 1) & 15, ep === 64 ? NO_SQUARE : ep, flags >>> 16, words[offset + FIELD.fullmoves]!);
}

export function packPositions(positions: readonly Position[]): Uint32Array {
  const out = new Uint32Array(positions.length * POSITION_WORDS);
  positions.forEach((position, i) => packPosition(position, out, i * POSITION_WORDS));
  return out;
}
