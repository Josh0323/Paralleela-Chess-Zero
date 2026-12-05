// Connect 4 on a 7 × 6 board: a move drops a disc into a column, four in a row in any direction wins, a full board draws
// Moves are column numbers '1'–'7' from the left, so a game is written as its moves, e.g. "4453"

import type { GameState, Side } from '../engine/game.js';

export const COLUMNS = 7;
export const ROWS = 6;

export type Connect4Status =
  | { readonly kind: 'ongoing' }
  | { readonly kind: 'win'; readonly winner: Side }
  | { readonly kind: 'draw' };

const ONGOING: Connect4Status = Object.freeze({ kind: 'ongoing' });
const DRAW: Connect4Status = Object.freeze({ kind: 'draw' });
const ALL_MOVES: readonly string[] = Object.freeze(Array.from({ length: COLUMNS }, (_, c) => String(c + 1)));
const DIRECTIONS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
] as const;

export class Connect4State implements GameState {
  // cells[column · ROWS + row], row 0 at the bottom: 0 empty, 1 the first player, 2 the second
  readonly #cells: Uint8Array;
  readonly #heights: Uint8Array;
  readonly #moves: string;
  readonly #status: Connect4Status;
  #legal: readonly string[] | undefined;

  private constructor(cells: Uint8Array, heights: Uint8Array, moves: string, status: Connect4Status) {
    this.#cells = cells;
    this.#heights = heights;
    this.#moves = moves;
    this.#status = status;
  }

  static initial(): Connect4State {
    return new Connect4State(new Uint8Array(COLUMNS * ROWS), new Uint8Array(COLUMNS), '', ONGOING);
  }

  static fromMoves(moves: string): Connect4State {
    let state = Connect4State.initial();
    for (const move of moves) state = state.play(move);
    return state;
  }

  get sideToMove(): Side {
    return this.#moves.length % 2 === 0 ? 'w' : 'b';
  }

  get ply(): number {
    return this.#moves.length;
  }

  /** Column and row from 0, row 0 at the bottom */
  cell(column: number, row: number): Side | null {
    const disc = this.#cells[column * ROWS + row];
    return disc === 1 ? 'w' : disc === 2 ? 'b' : null;
  }

  history(): readonly string[] {
    return [...this.#moves];
  }

  legalMoveIds(): readonly string[] {
    if (this.#legal === undefined) {
      this.#legal = this.#status.kind !== 'ongoing' ? [] : ALL_MOVES.filter((_, c) => this.#heights[c]! < ROWS);
    }
    return this.#legal;
  }

  play(move: string): Connect4State {
    const column = ALL_MOVES.indexOf(move);
    if (column < 0) throw new Error(`Malformed move ${JSON.stringify(move)}; moves are columns 1–${COLUMNS}`);
    if (this.#status.kind !== 'ongoing') throw new Error(`The game is over after ${this}`);
    const row = this.#heights[column]!;
    if (row === ROWS) throw new Error(`Column ${move} is full after ${this}`);
    const disc = this.sideToMove === 'w' ? 1 : 2;
    const cells = this.#cells.slice();
    const heights = this.#heights.slice();
    cells[column * ROWS + row] = disc;
    heights[column] = row + 1;
    const moves = this.#moves + move;
    const status = connectsFour(cells, column, row, disc)
      ? Object.freeze({ kind: 'win' as const, winner: this.sideToMove })
      : moves.length === COLUMNS * ROWS
        ? DRAW
        : ONGOING;
    return new Connect4State(cells, heights, moves, status);
  }

  status(): Connect4Status {
    return this.#status;
  }

  toString(): string {
    return this.#moves === '' ? 'the empty board' : `moves ${this.#moves}`;
  }
}

// Only lines through the new disc can have become four in a row
function connectsFour(cells: Uint8Array, column: number, row: number, disc: number): boolean {
  const at = (c: number, r: number) => c >= 0 && c < COLUMNS && r >= 0 && r < ROWS && cells[c * ROWS + r] === disc;
  return DIRECTIONS.some(([dc, dr]) => {
    let count = 1;
    for (let k = 1; at(column + k * dc, row + k * dr); k++) count++;
    for (let k = 1; at(column - k * dc, row - k * dr); k++) count++;
    return count >= 4;
  });
}
