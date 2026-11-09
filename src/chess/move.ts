/**
 * Move representation for the search tree and for future policy-index mapping
 *
 * A move is identified by its UCI long-algebraic string, for example 'e2e4', 'e1g1', or 'e7e8n'
 * This identifier depends only on the move itself and never on the position's move-generation order
 * The search will key edges (s, a) by this identifier, so it must be stable across runs, machines, and library versions
 *
 * Castling is encoded as the king's two-square move such as 'e1g1', following standard (non-Chess960) UCI
 * En passant is encoded as the capturing pawn's diagonal move such as 'e5d6', with no special marker
 * Promotion appends the promotion piece in lowercase, so 'e7e8q' and 'e7e8n' are distinct identifiers
 *
 * Within one legal position, (from, to, promotion) identifies a legal move uniquely
 * The adapter asserts this uniqueness rather than assuming it
 */

import { ChessAdapterError } from './errors.js';
import type { Color, PieceType, PromotionPiece, Square } from './types.js';
import { isPromotionPiece, isSquare } from './types.js';

declare const moveIdBrand: unique symbol;

/**
 * Canonical UCI move identifier
 *
 * The brand prevents arbitrary strings from being used as identifiers without passing through validation
 * Values are created only by formatMoveId, which toMoveId and legal-move generation both call
 */
export type MoveId = string & { readonly [moveIdBrand]: 'MoveId' };

/**
 * Architecture-neutral description of a move
 *
 * This is the minimal information a policy-index mapping needs
 * An 8x8x73 plane encoding would derive direction and distance from (from, to) and underpromotions from promotion
 * A flat move-list encoding would look up the UCI identifier directly
 * Neither encoding is assumed here because the policy layout of the pretrained inference model has not yet been verified
 */
export interface MoveSpec {
  readonly from: Square;
  readonly to: Square;
  /** Present exactly when the move is a promotion */
  readonly promotion?: PromotionPiece;
}

/** How a castling move was performed, or null for every other move */
export type CastlingSide = 'kingside' | 'queenside';

/**
 * A move that is legal in a specific position, with descriptive metadata
 *
 * Metadata such as san and isCapture is position-dependent and must not be reused across positions
 * Only id, from, to, and promotion are position-independent and suitable as search-tree keys
 */
export interface LegalMove extends MoveSpec {
  readonly id: MoveId;
  /** Color of the side making the move */
  readonly color: Color;
  /** Type of the moving piece before any promotion */
  readonly piece: PieceType;
  /** Type of the captured piece, which is 'p' for en passant */
  readonly captured?: PieceType;
  /** Standard Algebraic Notation for display only, never for identity */
  readonly san: string;
  /** True for every capture including en passant */
  readonly isCapture: boolean;
  readonly isEnPassant: boolean;
  readonly castling: CastlingSide | null;
  /** True for a pawn's initial two-square advance */
  readonly isDoublePawnPush: boolean;
}

const MOVE_ID_PATTERN = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/;

/**
 * Parses and structurally validates a UCI move string
 *
 * Validation is structural only, so 'a1a8' parses even though it is illegal in most positions
 * Legality is decided against a specific position by ChessState
 * Uppercase promotion letters, whitespace, null-move tokens, and same-square moves are rejected
 * Rejecting these keeps exactly one spelling per move, which keeps identifiers canonical
 * A promotion suffix is only allowed on a move to rank 1 or 8
 *
 * @param text - Candidate UCI string such as 'e7e8q'
 * @returns A frozen MoveSpec
 * @throws ChessAdapterError with code 'malformed-move' when the text is not a canonical UCI move
 */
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

/**
 * Builds the canonical identifier for a move description
 *
 * The spec is revalidated at runtime because UI or JSON callers can bypass TypeScript types
 *
 * @param spec - Move description
 * @returns The canonical UCI identifier
 * @throws ChessAdapterError with code 'malformed-move' when the spec is structurally invalid
 */
export function formatMoveId(spec: MoveSpec): MoveId {
  const valid = validateSpec(spec as unknown as RawSpec, JSON.stringify(spec));
  return (valid.from + valid.to + (valid.promotion ?? '')) as MoveId;
}

/**
 * Normalizes either accepted move input form into a canonical identifier
 *
 * @param move - A UCI string or a MoveSpec
 * @returns The canonical UCI identifier
 * @throws ChessAdapterError with code 'malformed-move' when the input is structurally invalid
 */
export function toMoveId(move: string | MoveSpec): MoveId {
  if (typeof move === 'string') {
    return formatMoveId(parseMoveId(move));
  }
  if (typeof move !== 'object' || move === null) {
    throw new ChessAdapterError('malformed-move', `Unsupported move input: ${String(move)}`);
  }
  return formatMoveId(move);
}

/**
 * Total order used for deterministic legal-move enumeration
 *
 * Comparison is by UTF-16 code units rather than localeCompare
 * Locale-aware collation can differ between browsers and Node, which would break cross-platform reproducibility
 * Under this order promotions sort as b < n < q < r for the same squares
 */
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
  // A promotion suffix on a non-back-rank move is rejected here
  // chess.js would otherwise silently ignore the suffix and play the plain move
  const toRank = to.charAt(1);
  if (toRank !== '1' && toRank !== '8') {
    throw new ChessAdapterError('malformed-move', `Promotion is only possible on rank 1 or 8: ${display}`);
  }
  return Object.freeze({ from, to, promotion });
}
