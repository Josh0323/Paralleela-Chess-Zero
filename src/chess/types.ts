// The string values match chess.js's, so converting at the adapter boundary is a checked identity mapping

export type Color = 'w' | 'b';

export type PieceType = 'p' | 'n' | 'b' | 'r' | 'q' | 'k';

export type PromotionPiece = 'q' | 'r' | 'b' | 'n';

export type File = 'a' | 'b' | 'c' | 'd' | 'e' | 'f' | 'g' | 'h';
export type Rank = '1' | '2' | '3' | '4' | '5' | '6' | '7' | '8';

export type Square = `${File}${Rank}`;

const FILES: readonly File[] = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
const RANKS: readonly Rank[] = ['1', '2', '3', '4', '5', '6', '7', '8'];
const PROMOTION_PIECES: readonly PromotionPiece[] = ['q', 'r', 'b', 'n'];

// For squares arriving from untyped sources such as JSON snapshots or UI input
export function isSquare(value: unknown): value is Square {
  return (
    typeof value === 'string' &&
    value.length === 2 &&
    (FILES as readonly string[]).includes(value.charAt(0)) &&
    (RANKS as readonly string[]).includes(value.charAt(1))
  );
}

export function isPromotionPiece(value: unknown): value is PromotionPiece {
  return typeof value === 'string' && (PROMOTION_PIECES as readonly string[]).includes(value);
}

export function opponent(color: Color): Color {
  return color === 'w' ? 'b' : 'w';
}
