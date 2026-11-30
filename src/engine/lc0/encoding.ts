// Input planes for lc0 networks in the INPUT_CLASSICAL_112_PLANE format, with lc0's default HistoryFill=fen_only
// Layout: [112, 8, 8] float32, square index = rank * 8 + file
//   0–103: 8 history steps × 13 planes, current position first: our P N B R Q K, their P N B R Q K, then all ones on a repetition
//     "Our" is always the side to move in the current position, also for older positions
//   104–111: our O-O-O, our O-O, their O-O-O, their O-O, all ones when black is to move, the fifty-move counter, zeros, ones
// With black to move every board is mirrored vertically, so the side to move always plays up the board
// The fifty-move plane is the raw ply count: lczero-training folds the 1/99 scale into the first layer's weights
// Known difference from lc0: ChessState.fromFen drops an en passant square no pawn can capture, while lc0 keeps it,
// so a start FEN with such a square encodes its padded history differently (see the tests)

import { Lc0Error } from './errors.js';

export const LC0_INPUT_PLANES = 112;
const LC0_PLANE_SIZE = 64;
/** Floats per position in the input tensor */
export const LC0_INPUT_SIZE = LC0_INPUT_PLANES * LC0_PLANE_SIZE;

export const HISTORY_STEPS = 8;
const PLANES_PER_STEP = 13;
const AUX_BASE = HISTORY_STEPS * PLANES_PER_STEP;
const PIECE_ORDER = 'pnbrqk';
const STARTPOS_KEY = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -';

interface ParsedFen {
  readonly placement: string;
  readonly turn: 'w' | 'b';
  readonly castling: string;
  readonly enPassant: string;
  readonly rule50: number;
}

function parseFen(fen: string): ParsedFen {
  const [placement, turn, castling, enPassant, rule50] = fen.split(' ');
  if (placement === undefined || (turn !== 'w' && turn !== 'b') || castling === undefined || enPassant === undefined) {
    throw new Lc0Error('invalid-history', `Malformed FEN in history: ${JSON.stringify(fen)}`);
  }
  return { placement, turn, castling, enPassant, rule50: Number(rule50 ?? '0') };
}

// lc0 treats two positions as equal when pieces, side to move, castling rights and the en passant square all match
function boardKey(fen: ParsedFen): string {
  return `${fen.placement} ${fen.turn} ${fen.castling} ${fen.enPassant}`;
}

/** Piece letters indexed by square, a1 = 0 */
function squares(placement: string): (string | undefined)[] {
  const board: (string | undefined)[] = new Array<string | undefined>(64).fill(undefined);
  const rows = placement.split('/');
  for (let row = 0; row < rows.length; row++) {
    const rank = 7 - row;
    let file = 0;
    for (const ch of rows[row]!) {
      if (ch >= '1' && ch <= '8') file += Number(ch);
      else board[rank * 8 + file++] = ch;
    }
  }
  return board;
}

// Per position: 1 + the count of the most recent identical earlier position, else 0
// The search back stops at the last capture or pawn move, since no earlier position can be identical
export function lc0RepetitionCounts(fens: readonly string[]): number[] {
  const parsed = fens.map(parseFen);
  const counts: number[] = [];
  for (let i = 0; i < parsed.length; i++) {
    let count = 0;
    const key = boardKey(parsed[i]!);
    for (let j = i - 2; j >= 0; j -= 2) {
      if (boardKey(parsed[j]!) === key) {
        count = counts[j]! + 1;
        break;
      }
      if (parsed[j]!.rule50 === 0) break;
    }
    counts.push(count);
  }
  return counts;
}

// Encodes the last position of fens (oldest first); out must be zero in the written range, and offset packs a batch
export function encodeClassical112(
  fens: readonly string[],
  out: Float32Array = new Float32Array(LC0_INPUT_SIZE),
  offset = 0,
): Float32Array {
  if (fens.length === 0) {
    throw new Lc0Error('invalid-history', 'Cannot encode an empty history');
  }
  const current = parseFen(fens[fens.length - 1]!);
  const black = current.turn === 'b';
  const repetitions = lc0RepetitionCounts(fens);
  const fillPlane = (plane: number, value: number): void => {
    out.fill(value, offset + plane * LC0_PLANE_SIZE, offset + (plane + 1) * LC0_PLANE_SIZE);
  };

  // HistoryFill=fen_only pads missing history with the oldest position unless that is exactly the start position
  const oldest = parseFen(fens[0]!);
  const fill = boardKey(oldest) !== STARTPOS_KEY;

  for (let step = 0; step < HISTORY_STEPS; step++) {
    const index = fens.length - 1 - step;
    if (index < 0 && !fill) break;
    const position = index < 0 ? oldest : parseFen(fens[index]!);
    const board = squares(position.placement);

    // A padded copy of a position with an en passant square takes back the double pawn push
    if (index < 0 && position.enPassant !== '-') {
      const file = position.enPassant.charCodeAt(0) - 97;
      const [from, to] = position.enPassant.charAt(1) === '3' ? [1, 3] : [6, 4];
      board[from * 8 + file] = board[to * 8 + file];
      board[to * 8 + file] = undefined;
    }

    const base = step * PLANES_PER_STEP;
    for (let square = 0; square < 64; square++) {
      const piece = board[square];
      if (piece === undefined) continue;
      const ours = (piece === piece.toUpperCase()) !== black;
      const type = PIECE_ORDER.indexOf(piece.toLowerCase());
      const rank = square >> 3;
      const target = (black ? 7 - rank : rank) * 8 + (square & 7);
      out[offset + (base + type + (ours ? 0 : 6)) * LC0_PLANE_SIZE + target] = 1;
    }
    if (index >= 0 && repetitions[index]! >= 1) fillPlane(base + 12, 1);
  }

  const [usQueen, usKing, themQueen, themKing] = black ? ['q', 'k', 'Q', 'K'] : ['Q', 'K', 'q', 'k'];
  if (current.castling.includes(usQueen!)) fillPlane(AUX_BASE + 0, 1);
  if (current.castling.includes(usKing!)) fillPlane(AUX_BASE + 1, 1);
  if (current.castling.includes(themQueen!)) fillPlane(AUX_BASE + 2, 1);
  if (current.castling.includes(themKing!)) fillPlane(AUX_BASE + 3, 1);
  if (black) fillPlane(AUX_BASE + 4, 1);
  fillPlane(AUX_BASE + 5, current.rule50);
  fillPlane(AUX_BASE + 7, 1);
  return out;
}
