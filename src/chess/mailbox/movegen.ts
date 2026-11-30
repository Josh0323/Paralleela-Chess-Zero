// Legal moves by generating pseudo-legal moves and keeping those that leave the mover's king unattacked
// Moves are u32 keys in the layout of src/gpu/move-key.ts, so ascending keys are MoveId order

import {
  BISHOP,
  BLACK,
  BLACK_KINGSIDE,
  BLACK_QUEENSIDE,
  KING,
  KNIGHT,
  NO_SQUARE,
  PAWN,
  QUEEN,
  ROOK,
  WHITE_KINGSIDE,
  WHITE_QUEENSIDE,
  createPosition,
  type Position,
} from './position.js';

// Promotion digit in a key: none 0, b 1, n 2, q 3, r 4
const PROMOTION_DIGIT = [0, 0, 2, 1, 4, 3, 0];
const PROMOTION_TYPE = [0, BISHOP, KNIGHT, QUEEN, ROOK];
const PROMOTIONS = [KNIGHT, BISHOP, ROOK, QUEEN];

const KNIGHT_STEPS = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]] as const;
const KING_STEPS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]] as const;
const ORTHOGONAL = [[1, 0], [0, 1], [-1, 0], [0, -1]] as const;
const DIAGONAL = [[1, 1], [-1, 1], [-1, -1], [1, -1]] as const;

// The castling right lost when a move leaves or lands on a rook's home square
const ROOK_HOME_RIGHT = new Map([[0, WHITE_QUEENSIDE], [7, WHITE_KINGSIDE], [56, BLACK_QUEENSIDE], [63, BLACK_KINGSIDE]]);

export function moveKey(from: number, to: number, promotion = 0): number {
  return ((((from & 7) * 8 + (from >> 3)) * 8 + (to & 7)) * 8 + (to >> 3)) * 5 + PROMOTION_DIGIT[promotion]!;
}

export function keyFrom(key: number): number {
  const index = Math.floor(key / 320);
  return (index & 7) * 8 + (index >> 3);
}

export function keyTo(key: number): number {
  const index = Math.floor(key / 5) % 64;
  return (index & 7) * 8 + (index >> 3);
}

/** The promoted piece type, or 0 */
export function keyPromotion(key: number): number {
  return PROMOTION_TYPE[key % 5]!;
}

const onBoard = (file: number, rank: number): boolean => file >= 0 && file < 8 && rank >= 0 && rank < 8;

/** by is 0 for white attackers, BLACK for black ones */
export function isAttacked(board: Uint8Array, sq: number, by: number): boolean {
  const file = sq & 7;
  const rank = sq >> 3;
  const pawnRank = by === BLACK ? rank + 1 : rank - 1;
  if (pawnRank >= 0 && pawnRank < 8) {
    if (file > 0 && board[pawnRank * 8 + file - 1] === (PAWN | by)) return true;
    if (file < 7 && board[pawnRank * 8 + file + 1] === (PAWN | by)) return true;
  }
  for (const [df, dr] of KNIGHT_STEPS) {
    if (onBoard(file + df, rank + dr) && board[(rank + dr) * 8 + file + df] === (KNIGHT | by)) return true;
  }
  for (const [df, dr] of KING_STEPS) {
    if (onBoard(file + df, rank + dr) && board[(rank + dr) * 8 + file + df] === (KING | by)) return true;
  }
  return rayAttack(board, file, rank, ORTHOGONAL, ROOK | by, QUEEN | by) || rayAttack(board, file, rank, DIAGONAL, BISHOP | by, QUEEN | by);
}

type Steps = readonly (readonly [number, number])[];

function rayAttack(board: Uint8Array, file: number, rank: number, directions: Steps, slider: number, queen: number): boolean {
  for (const [df, dr] of directions) {
    for (let f = file + df, r = rank + dr; onBoard(f, r); f += df, r += dr) {
      const piece = board[r * 8 + f]!;
      if (piece === 0) continue;
      if (piece === slider || piece === queen) return true;
      break;
    }
  }
  return false;
}

export function kingSquare(board: Uint8Array, color: number): number {
  return board.indexOf(KING | color);
}

export function inCheck(position: Position): boolean {
  return isAttacked(position.board, kingSquare(position.board, position.turn), position.turn ^ BLACK);
}

// Pseudo-legal moves as from | to << 6 | promotion << 12, castling included only when its squares are free and safe
function pseudoMoves(position: Position): number[] {
  const { board, turn } = position;
  const them = turn ^ BLACK;
  const moves: number[] = [];
  const forward = turn === BLACK ? -8 : 8;
  const startRank = turn === BLACK ? 6 : 1;
  const lastRank = turn === BLACK ? 0 : 7;
  const isEnemy = (piece: number): boolean => piece !== 0 && (piece & BLACK) === them;
  const addPawn = (from: number, to: number): void => {
    if (to >> 3 === lastRank) for (const promotion of PROMOTIONS) moves.push(from | (to << 6) | (promotion << 12));
    else moves.push(from | (to << 6));
  };
  const steps = (from: number, list: Steps): void => {
    for (const [df, dr] of list) {
      const f = (from & 7) + df;
      const r = (from >> 3) + dr;
      if (!onBoard(f, r)) continue;
      const target = board[r * 8 + f]!;
      if (target === 0 || isEnemy(target)) moves.push(from | ((r * 8 + f) << 6));
    }
  };
  const slides = (from: number, list: Steps): void => {
    for (const [df, dr] of list) {
      for (let f = (from & 7) + df, r = (from >> 3) + dr; onBoard(f, r); f += df, r += dr) {
        const target = board[r * 8 + f]!;
        if (target === 0 || isEnemy(target)) moves.push(from | ((r * 8 + f) << 6));
        if (target !== 0) break;
      }
    }
  };

  for (let from = 0; from < 64; from++) {
    const piece = board[from]!;
    if (piece === 0 || (piece & BLACK) !== turn) continue;
    switch (piece & 7) {
      case PAWN: {
        const one = from + forward;
        if (board[one] === 0) {
          addPawn(from, one);
          if (from >> 3 === startRank && board[one + forward] === 0) moves.push(from | ((one + forward) << 6));
        }
        for (const df of [-1, 1]) {
          const f = (from & 7) + df;
          if (f < 0 || f > 7) continue;
          const to = one + df;
          if (isEnemy(board[to]!)) addPawn(from, to);
          else if (to === position.ep) moves.push(from | (to << 6));
        }
        break;
      }
      case KNIGHT:
        steps(from, KNIGHT_STEPS);
        break;
      case BISHOP:
        slides(from, DIAGONAL);
        break;
      case ROOK:
        slides(from, ORTHOGONAL);
        break;
      case QUEEN:
        slides(from, ORTHOGONAL);
        slides(from, DIAGONAL);
        break;
      case KING:
        steps(from, KING_STEPS);
        break;
    }
  }

  const home = turn === BLACK ? 60 : 4;
  if (board[home] === (KING | turn)) {
    const kingside = turn === BLACK ? BLACK_KINGSIDE : WHITE_KINGSIDE;
    const queenside = turn === BLACK ? BLACK_QUEENSIDE : WHITE_QUEENSIDE;
    if (
      position.castling & kingside &&
      board[home + 1] === 0 &&
      board[home + 2] === 0 &&
      !isAttacked(board, home, them) &&
      !isAttacked(board, home + 1, them) &&
      !isAttacked(board, home + 2, them)
    ) {
      moves.push(home | ((home + 2) << 6));
    }
    if (
      position.castling & queenside &&
      board[home - 1] === 0 &&
      board[home - 2] === 0 &&
      board[home - 3] === 0 &&
      !isAttacked(board, home, them) &&
      !isAttacked(board, home - 1, them) &&
      !isAttacked(board, home - 2, them)
    ) {
      moves.push(home | ((home - 2) << 6));
    }
  }
  return moves;
}

// Plays the move on scratch, tests the mover's king, and restores scratch
function leavesKingSafe(position: Position, scratch: Uint8Array, move: number, king: number): boolean {
  const { turn } = position;
  const from = move & 63;
  const to = (move >> 6) & 63;
  const promotion = move >> 12;
  const moving = scratch[from]!;
  const captured = scratch[to]!;
  const type = moving & 7;
  const epPawn = type === PAWN && to === position.ep && captured === 0 && (from & 7) !== (to & 7) ? to + (turn === BLACK ? 8 : -8) : NO_SQUARE;
  const castleRook = type === KING && Math.abs(to - from) === 2 ? (to > from ? [to + 1, to - 1] : [to - 2, to + 1]) : null;

  scratch[to] = promotion === 0 ? moving : promotion | turn;
  scratch[from] = 0;
  if (epPawn !== NO_SQUARE) scratch[epPawn] = 0;
  if (castleRook !== null) {
    scratch[castleRook[1]!] = scratch[castleRook[0]!]!;
    scratch[castleRook[0]!] = 0;
  }
  const safe = !isAttacked(scratch, type === KING ? to : king, turn ^ BLACK);
  if (castleRook !== null) {
    scratch[castleRook[0]!] = scratch[castleRook[1]!]!;
    scratch[castleRook[1]!] = 0;
  }
  if (epPawn !== NO_SQUARE) scratch[epPawn] = PAWN | (turn ^ BLACK);
  scratch[from] = moving;
  scratch[to] = captured;
  return safe;
}

/** Ascending, so in MoveId order */
export function legalMoveKeys(position: Position): number[] {
  const scratch = position.board.slice();
  const king = kingSquare(scratch, position.turn);
  const keys: number[] = [];
  for (const move of pseudoMoves(position)) {
    if (leavesKingSafe(position, scratch, move, king)) keys.push(moveKey(move & 63, (move >> 6) & 63, move >> 12));
  }
  return keys.sort((a, b) => a - b);
}

// chess.js prints the en passant square in a FEN only when some pawn can legally capture onto it
export function epCaptureLegal(position: Position): boolean {
  const { board, turn, ep } = position;
  if (ep === NO_SQUARE) return false;
  const pushed = ep + (turn === BLACK ? 8 : -8);
  const scratch = board.slice();
  const king = kingSquare(scratch, turn);
  for (const df of [-1, 1]) {
    const f = (pushed & 7) + df;
    if (f < 0 || f > 7 || scratch[pushed + df] !== (PAWN | turn)) continue;
    if (leavesKingSafe(position, scratch, (pushed + df) | (ep << 6), king)) return true;
  }
  return false;
}

export function makeMove(position: Position, key: number): Position {
  const from = keyFrom(key);
  const to = keyTo(key);
  const promotion = keyPromotion(key);
  const { turn } = position;
  const them = turn ^ BLACK;
  const board = position.board.slice();
  const piece = board[from]!;
  const type = piece & 7;
  const captured = board[to]!;
  const epCapture = type === PAWN && to === position.ep && captured === 0 && (from & 7) !== (to & 7);

  board[to] = promotion === 0 ? piece : promotion | turn;
  board[from] = 0;
  if (epCapture) board[to + (turn === BLACK ? 8 : -8)] = 0;

  let castling = position.castling;
  if (type === KING) {
    castling &= turn === BLACK ? ~(BLACK_KINGSIDE | BLACK_QUEENSIDE) : ~(WHITE_KINGSIDE | WHITE_QUEENSIDE);
    if (to - from === 2) {
      board[to - 1] = board[to + 1]!;
      board[to + 1] = 0;
    } else if (from - to === 2) {
      board[to + 1] = board[to - 2]!;
      board[to - 2] = 0;
    }
  }
  castling &= ~((ROOK_HOME_RIGHT.get(from) ?? 0) | (ROOK_HOME_RIGHT.get(to) ?? 0));

  // Set whenever an enemy pawn stands beside the pushed pawn, as chess.js does, pinned or not
  let ep = NO_SQUARE;
  if (type === PAWN && Math.abs(to - from) === 16) {
    const file = to & 7;
    if ((file > 0 && board[to - 1] === (PAWN | them)) || (file < 7 && board[to + 1] === (PAWN | them))) ep = (from + to) >> 1;
  }
  const halfmoves = type === PAWN || captured !== 0 ? 0 : position.halfmoves + 1;
  const fullmoves = turn === BLACK ? position.fullmoves + 1 : position.fullmoves;
  return createPosition(board, them, castling, ep, halfmoves, fullmoves);
}

// chess.js's patterns: bare kings, one minor piece, or bishops only with all of them on one square color
export function insufficientMaterial(position: Position): boolean {
  let pieces = 0;
  let bishops = 0;
  let knights = 0;
  let lightBishops = 0;
  for (let sq = 0; sq < 64; sq++) {
    const piece = position.board[sq]!;
    if (piece === 0) continue;
    pieces++;
    if ((piece & 7) === KNIGHT) knights++;
    if ((piece & 7) === BISHOP) {
      bishops++;
      lightBishops += ((sq & 7) + (sq >> 3)) & 1;
    }
  }
  if (pieces === 2) return true;
  if (pieces === 3 && (bishops === 1 || knights === 1)) return true;
  return pieces === bishops + 2 && (lightBishops === 0 || lightBishops === bishops);
}

export function perft(position: Position, depth: number): number {
  if (depth === 0) return 1;
  const keys = legalMoveKeys(position);
  if (depth === 1) return keys.length;
  let nodes = 0;
  for (const key of keys) nodes += perft(makeMove(position, key), depth - 1);
  return nodes;
}
