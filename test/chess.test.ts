import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import { ChessAdapterError, ChessState, STANDARD_START_FEN, createRng } from '../src/index.js';
import { PERFT_POSITIONS, type PerftTally } from './fixtures/perft-positions.js';
import { FOOLS_MATE, START, playAll } from './helpers.js';

const REPEAT = ['g1f3', 'g8f6', 'f3g1', 'f6g8'];

describe('moves', () => {
  it('starts from the standard position with 20 legal moves', () => {
    expect(START.fen()).toBe(STANDARD_START_FEN);
    expect(START.legalMoveIds()).toHaveLength(20);
    expect(START.status()).toEqual({ kind: 'ongoing' });
    expect(START.findLegalMove('g1f3')?.san).toBe('Nf3');
  });

  it('castles on both sides and loses a right when its rook moves', () => {
    const state = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
    expect(state.play('e1g1').fen()).toBe('r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1');
    expect(state.play('e1c1').fen()).toBe('r3k2r/8/8/8/8/8/8/2KR3R b kq - 1 1');
    const moved = playAll(state, ['h1h2', 'h8h7', 'h2h1', 'h7h8']);
    expect(moved.legalMoveIds()).toContain('e1c1');
    expect(moved.legalMoveIds()).not.toContain('e1g1');
  });

  it('never castles out of or through check', () => {
    const through = ChessState.fromFen('r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1').legalMoveIds();
    expect(through).toContain('e1c1');
    expect(through).not.toContain('e1g1');
    const inCheck = ChessState.fromFen('r3k2r/8/8/8/8/8/4r3/R3K2R w KQkq - 0 1').legalMoveIds();
    expect(inCheck).not.toContain('e1c1');
    expect(inCheck).not.toContain('e1g1');
  });

  it('captures en passant only on the next move', () => {
    const ready = playAll(START, ['e2e4', 'a7a6', 'e4e5', 'd7d5']);
    expect(ready.play('e5d6').fen()).toBe('rnbqkbnr/1pp1pppp/p2P4/8/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3');
    expect(playAll(ready, ['b1c3', 'a6a5']).legalMoveIds()).not.toContain('e5d6');
  });

  it('offers all four promotions', () => {
    const state = ChessState.fromFen('7k/P7/8/8/8/8/8/K7 w - - 0 1');
    expect(state.legalMoveIds().filter((id) => id.startsWith('a7a8'))).toEqual(['a7a8b', 'a7a8n', 'a7a8q', 'a7a8r']);
    expect(state.play('a7a8n').fen()).toBe('N6k/8/8/8/8/8/8/K7 b - - 0 1');
  });

  it('rejects illegal and malformed moves and invalid FENs', () => {
    expect(() => START.play('e2e5')).toThrow(ChessAdapterError);
    expect(() => START.play('nonsense')).toThrow(ChessAdapterError);
    expect(() => ChessState.fromFen('not a fen')).toThrow(ChessAdapterError);
    expect(START.fen()).toBe(STANDARD_START_FEN);
  });
});

describe('game status', () => {
  it('detects checkmate and stalemate', () => {
    expect(playAll(START, FOOLS_MATE).status()).toEqual({ kind: 'checkmate', winner: 'b' });
    expect(ChessState.fromFen('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1').status()).toEqual({ kind: 'draw', reasons: ['stalemate'] });
  });

  it('draws by the fifty-move rule on the hundredth half-move', () => {
    const state = ChessState.fromFen('7k/8/6K1/8/8/8/8/R7 w - - 99 80');
    expect(state.status().kind).toBe('ongoing');
    expect(state.play('a1a2').status()).toEqual({ kind: 'draw', reasons: ['fifty-move-rule'] });
  });

  it('draws on the third occurrence of a position, not before', () => {
    const twice = playAll(START, REPEAT);
    expect(twice.status().kind).toBe('ongoing');
    expect(playAll(twice, REPEAT).status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });

  it('draws on insufficient material', () => {
    expect(ChessState.fromFen('8/8/8/8/8/8/8/KB5k w - - 0 1').status()).toEqual({ kind: 'draw', reasons: ['insufficient-material'] });
    expect(ChessState.fromFen('7k/8/8/8/8/8/8/KR6 w - - 0 1').status().kind).toBe('ongoing');
  });
});

describe('history', () => {
  it('never changes a state after it is made', () => {
    const e4 = START.play('e2e4');
    const d4 = START.play('d2d4');
    expect(START.history()).toEqual([]);
    expect(e4.history()).toEqual(['e2e4']);
    expect(d4.history()).toEqual(['d2d4']);
    expect(START.fen()).toBe(STANDARD_START_FEN);
  });

  it('keeps repetition history through a JSON snapshot', () => {
    const twice = playAll(START, REPEAT);
    const restored = ChessState.fromSnapshot(JSON.parse(JSON.stringify(twice)));
    expect(restored.fen()).toBe(twice.fen());
    expect(restored.history()).toEqual(twice.history());
    expect(playAll(restored, REPEAT).status().kind).toBe('draw');
  });
});

function perft(state: ChessState, depth: number, tally?: { -readonly [K in keyof PerftTally]: number }): number {
  if (depth === 1 && tally === undefined) return state.legalMoves().length;
  let nodes = 0;
  for (const move of state.legalMoves()) {
    const child = state.play(move);
    if (depth > 1) {
      nodes += perft(child, depth - 1, tally);
      continue;
    }
    nodes++;
    tally!.captures += move.isCapture ? 1 : 0;
    tally!.enPassant += move.isEnPassant ? 1 : 0;
    tally!.castles += move.castling !== null ? 1 : 0;
    tally!.promotions += move.promotion !== undefined ? 1 : 0;
    tally!.checks += child.inCheck() ? 1 : 0;
    tally!.checkmates += child.status().kind === 'checkmate' ? 1 : 0;
  }
  return nodes;
}

describe('perft matches the Chess Programming Wiki', () => {
  for (const position of PERFT_POSITIONS) {
    for (const [depth, expected] of Object.entries(position.tallies)) {
      it(`${position.name}, depth ${depth}`, { timeout: 120_000 }, () => {
        const tally = { nodes: 0, captures: 0, enPassant: 0, castles: 0, promotions: 0, checks: 0, checkmates: 0 };
        tally.nodes = perft(ChessState.fromFen(position.fen), Number(depth), tally);
        expect(tally).toEqual(expected);
      });
    }
    for (const [depth, expected] of Object.entries(position.nodes)) {
      it(`${position.name}, depth ${depth} nodes`, { timeout: 120_000 }, () => {
        expect(perft(ChessState.fromFen(position.fen), Number(depth))).toBe(expected);
      });
    }
  }
});

describe('random games agree with chess.js', () => {
  it.each(PERFT_POSITIONS.map((p, i) => [p.name, p.fen, i] as const))('from %s', (_name, fen, i) => {
    const rng = createRng(4242 + i);
    for (let game = 0; game < 4; game++) {
      const chess = new Chess(fen);
      let state = ChessState.fromFen(fen);
      for (let ply = 0; ply < 150; ply++) {
        expect(state.fen()).toBe(chess.fen());
        expect(state.inCheck()).toBe(chess.inCheck());
        const ids = state.legalMoveIds();
        expect([...ids].sort()).toEqual(chess.moves({ verbose: true }).map((m) => m.lan).sort());
        if (ids.length === 0) {
          expect(state.status().kind).toBe(chess.isCheckmate() ? 'checkmate' : 'draw');
          break;
        }
        const id = ids[Math.floor(rng() * ids.length)]!;
        chess.move(id);
        state = state.play(id);
      }
    }
  });
});
