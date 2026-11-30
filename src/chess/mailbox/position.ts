// Mailbox chess position shared by the CPU rules and the WGSL kernels, which mirror these functions one for one
// Square = rank · 8 + file with a1 = 0; a piece is its type (pawn 1 … king 6) plus 8 when black; 0 is empty
// Semantics follow chess.js 1.4.0 exactly, because ChessState must keep behaving as it did on chess.js

import { hash32 } from '../../engine/rng.js';

export const PAWN = 1;
export const KNIGHT = 2;
export const BISHOP = 3;
export const ROOK = 4;
export const QUEEN = 5;
export const KING = 6;
export const BLACK = 8;

/** Castling bits, in FEN order KQkq */
export const WHITE_KINGSIDE = 1;
export const WHITE_QUEENSIDE = 2;
export const BLACK_KINGSIDE = 4;
export const BLACK_QUEENSIDE = 8;

export const NO_SQUARE = -1;

export interface Position {
  readonly board: Uint8Array;
  /** 0 when white is to move, BLACK when black is */
  readonly turn: number;
  readonly castling: number;
  // Set after a double push whenever an enemy pawn stands beside the pawn, even a pinned one, as chess.js sets it;
  // the FEN prints it only when the capture is legal
  readonly ep: number;
  readonly halfmoves: number;
  readonly fullmoves: number;
  /** 64-bit Zobrist hash as two u32 halves, over board, turn, castling and ep */
  readonly hashLo: number;
  readonly hashHi: number;
}

const PIECE_LETTERS = ' pnbrqk';
const FILES = 'abcdefgh';

export const square = (file: number, rank: number): number => rank * 8 + file;
export const squareName = (sq: number): string => FILES[sq & 7]! + String((sq >> 3) + 1);

// Keys come from a hash of their index, so the WGSL side computes the same keys without a table
export const KEY_SALT = 0x9e3779b9;
export const CASTLING_KEY_BASE = 15 * 64;
export const EP_KEY_BASE = CASTLING_KEY_BASE + 16;
export const SIDE_KEY = EP_KEY_BASE + 8;

export function zobristKey(index: number, half: 0 | 1): number {
  return hash32((((index << 1) | half) + KEY_SALT) >>> 0);
}

export function positionHash(board: Uint8Array, turn: number, castling: number, ep: number): [number, number] {
  let lo = zobristKey(CASTLING_KEY_BASE + castling, 0);
  let hi = zobristKey(CASTLING_KEY_BASE + castling, 1);
  for (let sq = 0; sq < 64; sq++) {
    const piece = board[sq]!;
    if (piece === 0) continue;
    lo ^= zobristKey(piece * 64 + sq, 0);
    hi ^= zobristKey(piece * 64 + sq, 1);
  }
  if (ep !== NO_SQUARE) {
    lo ^= zobristKey(EP_KEY_BASE + (ep & 7), 0);
    hi ^= zobristKey(EP_KEY_BASE + (ep & 7), 1);
  }
  if (turn === BLACK) {
    lo ^= zobristKey(SIDE_KEY, 0);
    hi ^= zobristKey(SIDE_KEY, 1);
  }
  return [lo >>> 0, hi >>> 0];
}

export function createPosition(
  board: Uint8Array,
  turn: number,
  castling: number,
  ep: number,
  halfmoves: number,
  fullmoves: number,
): Position {
  const [hashLo, hashHi] = positionHash(board, turn, castling, ep);
  return { board, turn, castling, ep, halfmoves, fullmoves, hashLo, hashHi };
}

// Expects a FEN that chess.js has already validated and normalized
export function positionFromFen(fen: string): Position {
  const [placement, side, rights, epField, halfmoves, fullmoves] = fen.split(' ');
  const board = new Uint8Array(64);
  const rows = placement!.split('/');
  for (let row = 0; row < 8; row++) {
    let file = 0;
    for (const ch of rows[row]!) {
      if (ch >= '1' && ch <= '8') {
        file += Number(ch);
      } else {
        const lower = ch.toLowerCase();
        board[square(file++, 7 - row)] = PIECE_LETTERS.indexOf(lower) | (ch === lower ? BLACK : 0);
      }
    }
  }
  let castling = 0;
  if (rights!.includes('K')) castling |= WHITE_KINGSIDE;
  if (rights!.includes('Q')) castling |= WHITE_QUEENSIDE;
  if (rights!.includes('k')) castling |= BLACK_KINGSIDE;
  if (rights!.includes('q')) castling |= BLACK_QUEENSIDE;
  const ep = epField === '-' ? NO_SQUARE : square(FILES.indexOf(epField!.charAt(0)), Number(epField!.charAt(1)) - 1);
  return createPosition(board, side === 'b' ? BLACK : 0, castling, ep, Number(halfmoves), Number(fullmoves));
}

/** Identical to chess.js fen(): the en passant square appears only when a legal capture onto it exists */
export function positionToFen(position: Position, epLegal: boolean): string {
  const { board } = position;
  const rows: string[] = [];
  for (let rank = 7; rank >= 0; rank--) {
    let row = '';
    let empty = 0;
    for (let file = 0; file < 8; file++) {
      const piece = board[square(file, rank)]!;
      if (piece === 0) {
        empty++;
        continue;
      }
      if (empty > 0) row += String(empty);
      empty = 0;
      const letter = PIECE_LETTERS[piece & 7]!;
      row += piece & BLACK ? letter : letter.toUpperCase();
    }
    rows.push(empty > 0 ? row + String(empty) : row);
  }
  let rights = '';
  if (position.castling & WHITE_KINGSIDE) rights += 'K';
  if (position.castling & WHITE_QUEENSIDE) rights += 'Q';
  if (position.castling & BLACK_KINGSIDE) rights += 'k';
  if (position.castling & BLACK_QUEENSIDE) rights += 'q';
  const ep = position.ep !== NO_SQUARE && epLegal ? squareName(position.ep) : '-';
  return `${rows.join('/')} ${position.turn === BLACK ? 'b' : 'w'} ${rights || '-'} ${ep} ${position.halfmoves} ${position.fullmoves}`;
}
