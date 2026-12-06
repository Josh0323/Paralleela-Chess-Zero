import { describe, expect, it } from 'vitest';

import { ChessState, createRng, toMoveId } from '../src/index.js';
import { chessUi } from './chess';
import { createGame, currentProgress, reduce, sampleByVisits, type EngineProgressReport, type EngineReport, type GameEvent, type GameState, type Players } from './controller';

function report(move: string): EngineReport {
  return { move: toMoveId(move), rootWdl: null, nodes: 1, children: [], stopReason: 'budget', timeMs: 1 };
}

function progressReport(move: string, nodes: number): EngineProgressReport {
  return { move: toMoveId(move), rootWdl: null, nodes, children: [], timeMs: 1 };
}

const CHESS = chessUi().rules;

const run = (state: GameState<ChessState>, ...events: GameEvent<ChessState>[]) => events.reduce(reduce, state);
const reply = (requestId: number, move: string): GameEvent<ChessState> => ({ type: 'engineMove', requestId, report: report(move) });
const progress = (requestId: number, move: string, nodes: number): GameEvent<ChessState> => ({ type: 'engineProgress', requestId, report: progressReport(move, nodes) });
const human = (move: string): GameEvent<ChessState> => ({ type: 'humanMove', move });

function requestIdOf(state: GameState<ChessState>): number | null {
  if (state.turn.kind !== 'engine') throw new Error(`expected engine turn, got ${state.turn.kind}`);
  return state.turn.requestId;
}

const whitePlays: Players = { w: 'human', b: 'engine' };
const blackPlays: Players = { w: 'engine', b: 'human' };
const bothEngine: Players = { w: 'engine', b: 'engine' };

const readyW: GameEvent<ChessState> = { type: 'engineReady', side: 'w' };
const readyB: GameEvent<ChessState> = { type: 'engineReady', side: 'b' };
const undo: GameEvent<ChessState> = { type: 'undo' };
const redo: GameEvent<ChessState> = { type: 'redo' };
const LOADED = ChessState.initial().play('e2e4').play('e7e5').play('g1f3');
const LABELS = ['e4', 'e5', 'Nf3'];

describe('playing the engine', () => {
  it('lets the human move while the engine loads, then requests a search', () => {
    const state = run(createGame(CHESS, whitePlays), human('e2e4'));
    expect(state.labels).toEqual(['e4']);
    expect(requestIdOf(state)).toBeNull();
    expect(requestIdOf(run(state, readyB))).toBe(1);
  });

  it('alternates human and engine moves', () => {
    const state = run(createGame(CHESS, whitePlays), readyB, human('e2e4'), reply(1, 'e7e5'));
    expect(state.turn.kind).toBe('human');
    expect(state.labels).toEqual(['e4', 'e5']);
    expect(state.lastSearch?.report.move).toBe('e7e5');
  });

  it('ignores illegal human moves and moves during the engine turn', () => {
    const state = run(createGame(CHESS, whitePlays), readyB);
    expect(reduce(state, human('e2e5'))).toBe(state);
    const searching = run(createGame(CHESS, blackPlays), readyW);
    expect(reduce(searching, human('e7e5'))).toBe(searching);
  });

  it('drops stale engine replies, including those from before New Game', () => {
    const before = run(createGame(CHESS, blackPlays), readyW);
    expect(reduce(before, reply(99, 'e2e4'))).toBe(before);
    const after = reduce(before, { type: 'newGame', players: blackPlays });
    expect(requestIdOf(after)).toBe(2);
    expect(reduce(after, reply(1, 'e2e4'))).toBe(after);
  });

  it('turns an illegal engine move into an error and recovers after retry', () => {
    const failed = run(createGame(CHESS, blackPlays), readyW, reply(1, 'e2e5'));
    expect(failed.engines.w.kind).toBe('error');
    expect(failed.labels).toEqual([]);
    expect(requestIdOf(run(failed, { type: 'retry', side: 'w' }, readyW))).toBe(2);
  });

  it('ends on checkmate and stalemate', () => {
    const mated = run(createGame(CHESS, whitePlays), readyB, human('f2f3'), reply(1, 'e7e5'), human('g2g4'), reply(2, 'd8h4'));
    expect(mated.turn).toEqual({ kind: 'over', result: { kind: 'checkmate', winner: 'b' } });
    const stalemate = run(createGame(CHESS, whitePlays, ChessState.fromFen('k7/8/8/1Q6/8/8/8/7K w - - 0 1')), human('b5b6'));
    expect(stalemate.turn).toEqual({ kind: 'over', result: { kind: 'draw', reasons: ['stalemate'] } });
  });
});

describe('loading a game', () => {
  it('opens at the final position, with the engine already searching for the side to move', () => {
    const state = run(createGame(CHESS, bothEngine), readyW, readyB, { type: 'loadGame', position: LOADED, labels: LABELS });
    expect(state.labels).toEqual(LABELS);
    expect(requestIdOf(state)).toBe(2);
    const back = run(state, undo, undo);
    expect(back.position.history()).toEqual(['e2e4']);
    expect(run(back, redo, redo).labels).toEqual(LABELS);
  });

  it('ignores labels that do not match the history', () => {
    const state = createGame(CHESS, whitePlays);
    expect(reduce(state, { type: 'loadGame', position: LOADED, labels: ['e4'] })).toBe(state);
  });
});

describe('engine vs engine', () => {
  it('starts each side searching as soon as it becomes its turn, without waiting for a step', () => {
    const start = run(createGame(CHESS, bothEngine), readyW, readyB);
    expect(requestIdOf(start)).toBe(1);
    const played = run(start, reply(1, 'e2e4'));
    expect(played.labels).toEqual(['e4']);
    expect(requestIdOf(played)).toBe(2);
  });
});

describe('live search progress', () => {
  it('surfaces the running search through currentProgress, then clears once it finishes', () => {
    const state = run(createGame(CHESS, blackPlays), readyW);
    expect(currentProgress(state)).toBeNull();
    const ticking = run(state, progress(1, 'e2e3', 10));
    expect(currentProgress(ticking)?.report.nodes).toBe(10);
    const played = run(ticking, reply(1, 'e2e4'));
    expect(currentProgress(played)).toBeNull();
  });

  it('ignores a progress tick for a stale request', () => {
    const state = run(createGame(CHESS, blackPlays), readyW);
    expect(reduce(state, progress(99, 'e2e3', 10))).toBe(state);
  });
});

describe('changing players', () => {
  it('hands the side to move to the human, dropping the engine search', () => {
    const taken = run(createGame(CHESS, blackPlays), readyW, { type: 'setPlayers', players: whitePlays });
    expect(taken.turn.kind).toBe('human');
    expect(reduce(taken, reply(1, 'e2e4'))).toBe(taken);
  });

  it('starts a search when the engine takes the side to move, if that side was already ready', () => {
    const state = run(createGame(CHESS, whitePlays), readyW, readyB, { type: 'setPlayers', players: blackPlays });
    expect(requestIdOf(state)).toBe(1);
  });
});

describe('undo and redo', () => {
  it('takes back to the human move against the engine and replays both plies', () => {
    const played = run(createGame(CHESS, whitePlays), readyB, human('e2e4'), reply(1, 'e7e5'));
    const back = reduce(played, undo);
    expect(back.labels).toEqual([]);
    expect(back.turn.kind).toBe('human');
    const again = reduce(back, redo);
    expect(again.labels).toEqual(['e4', 'e5']);
    expect(again.lastSearch).toBe(played.lastSearch);
  });

  it('drops a running search when undoing during the engine turn', () => {
    const state = run(createGame(CHESS, whitePlays), readyB, human('e2e4'), undo);
    expect(state.turn.kind).toBe('human');
    expect(reduce(state, reply(1, 'e7e5'))).toBe(state);
  });

  it('forgets the take-back once a new move is played', () => {
    const state = run(createGame(CHESS, whitePlays), readyB, human('e2e4'), reply(1, 'e7e5'), undo, human('d2d4'));
    expect(state.redo).toEqual([]);
    expect(reduce(state, redo)).toBe(state);
  });
});

const child = (move: string, visits: number) => ({ move, visits, q: 0, prior: 0 });

describe('sampleByVisits', () => {
  it('picks moves in proportion to their visits and never an unvisited one', () => {
    const children = [child('e2e4', 600), child('d2d4', 300), child('c2c4', 100), child('a2a3', 0)];
    const random = createRng(1);
    const counts = new Map<string, number>();
    for (let i = 0; i < 10_000; i++) {
      const move = sampleByVisits(children, random)!;
      counts.set(move, (counts.get(move) ?? 0) + 1);
    }
    expect(counts.get('a2a3')).toBeUndefined();
    expect(counts.get('e2e4')! / 10_000).toBeCloseTo(0.6, 1);
    expect(counts.get('d2d4')! / 10_000).toBeCloseTo(0.3, 1);
    expect(counts.get('c2c4')! / 10_000).toBeCloseTo(0.1, 1);
  });

  it('sharpens toward the best move at a lower temperature and drops moves under minShare', () => {
    const children = [child('e2e4', 600), child('d2d4', 300), child('c2c4', 100)];
    const random = createRng(2);
    const counts = new Map<string, number>();
    for (let i = 0; i < 10_000; i++) {
      const move = sampleByVisits(children, random, 0.5, 0.25)!;
      counts.set(move, (counts.get(move) ?? 0) + 1);
    }
    // 600² : 300², with c2c4 under a quarter of e2e4's visits
    expect(counts.get('c2c4')).toBeUndefined();
    expect(counts.get('e2e4')! / 10_000).toBeCloseTo(0.8, 1);
    expect(counts.get('d2d4')! / 10_000).toBeCloseTo(0.2, 1);
  });

  it('returns null when nothing was visited', () => {
    expect(sampleByVisits([child('e2e4', 0)], () => 0.5)).toBeNull();
  });

  it('handles a draw at the top of the range', () => {
    expect(sampleByVisits([child('e2e4', 3), child('d2d4', 1), child('c2c4', 0)], () => 1)).toBe('d2d4');
  });
});
