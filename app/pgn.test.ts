import { describe, expect, it } from 'vitest';

import { STANDARD_START_FEN } from '../src/index.js';
import { parseGame } from './pgn';

describe('parseGame', () => {
  it('reads a PGN with headers, comments and variations, keeping the history', () => {
    const pgn = `[Event "Casual"]
[White "A"]
[Black "B"]

1. e4 {[%clk 0:03:00]} e5 (1... c5 2. Nf3) 2. Nf3 Nc6 3. O-O-O?? 1-0`;
    expect(() => parseGame(pgn)).toThrow(/Could not read PGN/);

    const game = parseGame(pgn.replace(' 3. O-O-O??', ' 3. Bb5 a6 4. O-O'));
    expect(game.sans).toEqual(['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'O-O']);
    expect(game.position.startFen).toBe(STANDARD_START_FEN);
    expect(game.position.history()).toEqual(['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'e1g1']);
    expect(game.position.sideToMove).toBe('b');
  });

  it('starts from the FEN header', () => {
    const fen = '4k3/8/8/8/8/8/4P3/4K3 b - - 0 40';
    const game = parseGame(`[SetUp "1"]\n[FEN "${fen}"]\n\n40... Kd7 41. e4 *`);
    expect(game.position.startFen).toBe(fen);
    expect(game.sans).toEqual(['Kd7', 'e4']);
  });

  it('reads one-line movetext as PGN', () => {
    expect(parseGame('1. d4 d5 2. c4').sans).toEqual(['d4', 'd5', 'c4']);
  });

  it('reads a FEN as a position with no moves', () => {
    const game = parseGame('  r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3 \n');
    expect(game.sans).toEqual([]);
    expect(game.position.fen()).toBe('r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3');
  });

  it('reports the FEN error for something that looks like a FEN', () => {
    expect(() => parseGame('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq')).toThrow(/six/);
    expect(() => parseGame('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1')).toThrow(/Invalid FEN/);
    expect(parseGame('1. e4 e5 1/2-1/2').sans).toEqual(['e4', 'e5']);
    expect(() => parseGame('   ')).toThrow(/Paste/);
  });
});
