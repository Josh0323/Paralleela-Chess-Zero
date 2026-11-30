import { Chess } from 'chess.js';
import { ChessState } from '../src/index.js';

export interface LoadedGame {
  /** Carries the game's moves as history, so the network sees the earlier positions and repetitions count */
  readonly position: ChessState;
  /** One per move of position.history() */
  readonly sans: readonly string[];
}

// A single line that parses as a FEN is a position; anything else is read as PGN (headers, comments and variations allowed)
// Throws with a readable message when neither works
export function parseGame(text: string): LoadedGame {
  const trimmed = text.trim();
  if (trimmed === '') throw new Error('Paste a PGN or a FEN');
  if (!trimmed.includes('\n') && !trimmed.startsWith('[')) {
    let fenError: unknown;
    try {
      return { position: ChessState.fromFen(trimmed.replace(/\s+/g, ' ')), sans: [] };
    } catch (error) {
      fenError = error;
    }
    // A one-line movetext such as "1. e4 e5" is not a FEN; a line with ranks separated by slashes was meant as one
    if (/^[1-8pnbrqkPNBRQK]+(\/[1-8pnbrqkPNBRQK]+){7}\s/.test(trimmed)) throw fenError;
  }

  const game = new Chess();
  try {
    game.loadPgn(trimmed);
  } catch (error) {
    throw new Error(`Could not read PGN: ${error instanceof Error ? error.message : String(error)}`, { cause: error });
  }
  const history = game.history({ verbose: true });
  const startFen = history[0]?.before ?? game.fen();
  const position = ChessState.fromSnapshot({ startFen, moves: history.map((move) => move.lan) });
  return { position, sans: history.map((move) => move.san) };
}
