/**
 * Primitive chess vocabulary shared by the adapter, the future search, and future evaluators
 *
 * These types intentionally mirror standard chess notation rather than chess.js internals
 * Keeping them library-neutral lets a later GPU rules kernel or a different rules library satisfy the same contracts
 * The string values deliberately coincide with chess.js values so conversion at the adapter boundary is a validated identity mapping
 */

/** Side to move or piece owner, using FEN letters */
export type Color = 'w' | 'b';

/** Piece kinds using lowercase FEN letters, independent of color */
export type PieceType = 'p' | 'n' | 'b' | 'r' | 'q' | 'k';

/**
 * Pieces a pawn may promote to
 *
 * FIDE Laws of Chess (2023) Article 3.7.3.3 permits exactly queen, rook, bishop, or knight
 * Each choice is a distinct move, so the type excludes 'k' and 'p' at compile time
 */
export type PromotionPiece = 'q' | 'r' | 'b' | 'n';

export type File = 'a' | 'b' | 'c' | 'd' | 'e' | 'f' | 'g' | 'h';
export type Rank = '1' | '2' | '3' | '4' | '5' | '6' | '7' | '8';

/** Algebraic square name such as 'e4' */
export type Square = `${File}${Rank}`;

const FILES: readonly File[] = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
const RANKS: readonly Rank[] = ['1', '2', '3', '4', '5', '6', '7', '8'];
const PROMOTION_PIECES: readonly PromotionPiece[] = ['q', 'r', 'b', 'n'];

/**
 * Runtime guard for squares arriving from untyped sources such as JSON snapshots or UI input
 *
 * @param value - Any value
 * @returns True when the value is a lowercase algebraic square
 */
export function isSquare(value: unknown): value is Square {
  return (
    typeof value === 'string' &&
    value.length === 2 &&
    (FILES as readonly string[]).includes(value.charAt(0)) &&
    (RANKS as readonly string[]).includes(value.charAt(1))
  );
}

/**
 * Runtime guard for promotion choices
 *
 * @param value - Any value
 * @returns True when the value is one of 'q', 'r', 'b', 'n'
 */
export function isPromotionPiece(value: unknown): value is PromotionPiece {
  return typeof value === 'string' && (PROMOTION_PIECES as readonly string[]).includes(value);
}

/** Returns the opposing color */
export function opponent(color: Color): Color {
  return color === 'w' ? 'b' : 'w';
}
