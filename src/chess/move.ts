// A move is identified by its UCI string ('e2e4', 'e1g1', 'e7e8n'), which never depends on move-generation order
// Castling is the king's two-square move and en passant the pawn's diagonal move, as in standard (non-Chess960) UCI

import { ChessAdapterError } from './errors.js';
import type { Color, PieceType, PromotionPiece, Square } from './types.js';
import { isPromotionPiece, isSquare } from './types.js';

declare const moveIdBrand: unique symbol;

// The brand means a MoveId can only come from formatMoveId, which validates it
export type MoveId = string & { readonly [moveIdBrand]: 'MoveId' };

export interface MoveSpec {
  readonly from: Square;
  readonly to: Square;
  /** Present exactly when the move is a promotion */
  readonly promotion?: PromotionPiece;
}

export type CastlingSide = 'kingside' | 'queenside';

// Only id, from, to and promotion are position-independent; san and the flags must not be reused across positions
export interface LegalMove extends MoveSpec {
  readonly id: MoveId;
  readonly color: Color;
  /** The moving piece before any promotion */
  readonly piece: PieceType;
  /** 'p' for en passant */
  readonly captured?: PieceType;
  /** For display only, never for identity */
  readonly san: string;
  /** True for every capture including en passant */
  readonly isCapture: boolean;
  readonly isEnPassant: boolean;
  readonly castling: CastlingSide | null;
  readonly isDoublePawnPush: boolean;
}

const MOVE_ID_PATTERN = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/;

// Structural only ('a1a8' parses); legality is decided by ChessState
// Uppercase, whitespace, null moves and same-square moves are rejected, so every move has exactly one spelling
export function parseMoveId(text: string): MoveSpec {
  if (typeof text !== 'string') {
    throw new ChessAdapterError('malformed-move', `Move identifier must be a string, received ${typeof text}`);
  }
  const match = MOVE_ID_PATTERN.exec(text);
  if (match === null) {
    throw new ChessAdapterError('malformed-move', `Malformed UCI move identifier: ${JSON.stringify(text)}`);
  }
  const [, from, to, promotion] = match;
  return validateSpec({ from, to, promotion }, text);
}

// Revalidated at runtime because UI or JSON callers can bypass the types
export function formatMoveId(spec: MoveSpec): MoveId {
  const valid = validateSpec(spec as unknown as RawSpec, JSON.stringify(spec));
  return (valid.from + valid.to + (valid.promotion ?? '')) as MoveId;
}

export function toMoveId(move: string | MoveSpec): MoveId {
  if (typeof move === 'string') {
    return formatMoveId(parseMoveId(move));
  }
  if (typeof move !== 'object' || move === null) {
    throw new ChessAdapterError('malformed-move', `Unsupported move input: ${String(move)}`);
  }
  return formatMoveId(move);
}

// UTF-16 code units, not localeCompare, whose collation can differ between browsers and Node
export function compareMoveIds(a: MoveId, b: MoveId): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

interface RawSpec {
  from?: unknown;
  to?: unknown;
  promotion?: unknown;
}

function validateSpec(raw: RawSpec, display: string): MoveSpec {
  const { from, to, promotion } = raw;
  if (!isSquare(from) || !isSquare(to)) {
    throw new ChessAdapterError('malformed-move', `Move has invalid squares: ${display}`);
  }
  if (from === to) {
    throw new ChessAdapterError('malformed-move', `Move source and destination are identical: ${display}`);
  }
  if (promotion === undefined) {
    return Object.freeze({ from, to });
  }
  if (!isPromotionPiece(promotion)) {
    throw new ChessAdapterError('malformed-move', `Move has invalid promotion piece: ${display}`);
  }
  // chess.js would silently ignore a promotion suffix on a non-back-rank move and play the plain move
  const toRank = to.charAt(1);
  if (toRank !== '1' && toRank !== '8') {
    throw new ChessAdapterError('malformed-move', `Promotion is only possible on rank 1 or 8: ${display}`);
  }
  return Object.freeze({ from, to, promotion });
}
