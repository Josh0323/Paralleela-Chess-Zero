import { describe, expect, it } from 'vitest';

import { ChessState, toMoveId } from '../src/index.js';
import { createGame, reduce, type EngineReport, type GameEvent, type GameState } from './controller';
import { toPgn } from './pgn';
import { arrowMoves, nodesPerSecond, topMoves, wdlForWhite } from './report';

function report(move: string, children: [string, number, number][] = []): EngineReport {
  return {
    move: toMoveId(move),
    rootWdl: { w: 0.6, d: 0.3, l: 0.1 },
    nodes: 200,
    children: children.map(([id, visits, prior]) => ({ move: toMoveId(id), visits, q: 0.1, prior })),
    stopReason: 'budget',
    timeMs: 500,
  };
}

function run(state: GameState, ...events: GameEvent[]): GameState {
  return events.reduce(reduce, state);
}

const ready: GameEvent = { type: 'engineReady' };

describe('wdlForWhite', () => {
  it('keeps White to move as is and swaps W and L for Black to move', () => {
    const wdl = { w: 0.6, d: 0.3, l: 0.1 };
    expect(wdlForWhite(wdl, 'w')).toEqual({ white: 0.6, draw: 0.3, black: 0.1 });
    expect(wdlForWhite(wdl, 'b')).toEqual({ white: 0.1, draw: 0.3, black: 0.6 });
  });
});

describe('topMoves', () => {
  it('sorts by visits then prior, converts to SAN, and computes visit shares', () => {
    const root = ChessState.initial();
    const top = topMoves(root, report('e2e4', [['d2d4', 50, 0.2], ['e2e4', 120, 0.3], ['g1f3', 30, 0.4], ['c2c4', 0, 0.1]]));
    expect(top.map((m) => m.san)).toEqual(['e4', 'd4', 'Nf3']);
    expect(top[0]!.share).toBeCloseTo(0.6);
  });

  it('reports no share when nothing was visited', () => {
    const top = topMoves(ChessState.initial(), report('e2e4', [['e2e4', 0, 0.5]]));
    expect(top[0]!.share).toBeNull();
  });
});

describe('nodesPerSecond', () => {
  it('divides nodes by seconds', () => {
    expect(nodesPerSecond(report('e2e4'))).toBe(400);
  });
});

describe('arrowMoves', () => {
  const children: [string, number, number][] = [['e7e5', 60, 0.3], ['c7c5', 30, 0.3], ['g8f6', 10, 0.2], ['a7a6', 0, 0.2]];

  it('shows the visited top moves right after the engine moves', () => {
    const state = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5', children) });
    expect(arrowMoves(state)).toEqual([
      { from: 'e7', to: 'e5', best: true },
      { from: 'c7', to: 'c5', best: false },
      { from: 'g8', to: 'f6', best: false },
    ]);
  });

  it('clears once the human replies', () => {
    const state = run(
      createGame('w'),
      ready,
      { type: 'humanMove', move: 'e2e4' },
      { type: 'engineMove', requestId: 1, report: report('e7e5', children) },
      { type: 'humanMove', move: 'g1f3' },
    );
    expect(arrowMoves(state)).toEqual([]);
  });
});

describe('toPgn', () => {
  const players = { white: 'You', black: 'Engine' };
  const date = new Date(2026, 10, 9);

  it('writes the moves, headers and an open result', () => {
    const state = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5') });
    const pgn = toPgn(state, players, date);
    expect(pgn).toContain('[White "You"]');
    expect(pgn).toContain('[Date "2026.11.09"]');
    expect(pgn).toContain('[Result "*"]');
    expect(pgn).toContain('1. e4 e5');
  });

  it('records the result and a custom start position', () => {
    const start = ChessState.fromFen('3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1');
    const state = run(createGame('w', start), ready, { type: 'humanMove', move: 'e7e8n' }, { type: 'resign' });
    const pgn = toPgn(state, players, date);
    expect(pgn).toContain('[SetUp "1"]');
    expect(pgn).toContain('[FEN "3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1"]');
    expect(pgn).toContain('e8=N');
    expect(pgn).toContain('[Result "0-1"]');
    expect(pgn.trim().endsWith('0-1')).toBe(true);
  });
});
