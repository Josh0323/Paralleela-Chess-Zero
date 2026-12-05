// What the searches need from a two-player game; ChessState and Connect4State implement it

/** 'w' moves first */
export type Side = 'w' | 'b';

export interface GameState {
  readonly sideToMove: Side;
  legalMoveIds(): readonly string[];
  play(move: string): GameState;
  /** 'ongoing' and 'draw' mean the same in every game; any other kind means the side to move has lost */
  status(): { readonly kind: string };
  /** Names the position in error messages */
  toString(): string;
}

// UTF-16 code units, not localeCompare, whose collation can differ between browsers and Node
export function compareMoves(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}
