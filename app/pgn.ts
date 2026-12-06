import { Chess } from 'chess.js';
import { ChessState } from '../src/index.js';

interface LoadedGame {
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
    // A one-line movetext such as "1. e4 e5" is not a FEN; a first word with slashes was meant as one, unless it's the result 1/2-1/2
    const first = trimmed.split(/\s/, 1)[0]!;
    if (first.includes('/') && first !== '1/2-1/2') throw fenError;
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

// Standard PGN movetext with move numbers, e.g. "1. e4 e5 2. Nf3", or "40... Kd7 41. e4" from a FEN with Black to move first
export function formatPgn(sans: readonly string[], firstMoveNumber: number, blackToMoveFirst: boolean): string {
  const offset = blackToMoveFirst ? 1 : 0;
  const tokens: string[] = [];
  sans.forEach((san, i) => {
    const index = i + offset;
    if (index % 2 === 0) tokens.push(`${firstMoveNumber + index / 2}.`);
    else if (i === 0) tokens.push(`${firstMoveNumber}...`);
    tokens.push(san);
  });
  return tokens.join(' ');
}
