import { describe, expect, it } from 'vitest';

import { ChessState, toMoveId } from '../src/index.js';
import { createGame, reduce, resultScore, type EngineReport, type GameEvent, type GameState } from './controller';

function report(move: string): EngineReport {
  return { move: toMoveId(move), rootWdl: null, nodes: 1, children: [], stopReason: 'budget', timeMs: 1 };
}

const run = (state: GameState, ...events: GameEvent[]) => events.reduce(reduce, state);
const reply = (requestId: number, move: string): GameEvent => ({ type: 'engineMove', requestId, report: report(move) });
const human = (move: string): GameEvent => ({ type: 'humanMove', move });

function requestIdOf(state: GameState): number | null {
  if (state.turn.kind !== 'engine' && state.turn.kind !== 'analysis') throw new Error(`expected engine turn, got ${state.turn.kind}`);
  return state.turn.requestId;
}

const ready: GameEvent = { type: 'engineReady' };
const step: GameEvent = { type: 'step' };
const undo: GameEvent = { type: 'undo' };
const redo: GameEvent = { type: 'redo' };
const LOADED = ChessState.initial().play('e2e4').play('e7e5').play('g1f3');
const SANS = ['e4', 'e5', 'Nf3'];

describe('playing the engine', () => {
  it('lets the human move while the engine loads, then requests a search', () => {
    const state = run(createGame('w'), human('e2e4'));
    expect(state.sans).toEqual(['e4']);
    expect(requestIdOf(state)).toBeNull();
    expect(requestIdOf(run(state, ready))).toBe(1);
  });

  it('alternates human and engine moves', () => {
    const state = run(createGame('w'), ready, human('e2e4'), reply(1, 'e7e5'));
    expect(state.turn.kind).toBe('human');
    expect(state.sans).toEqual(['e4', 'e5']);
    expect(state.lastSearch?.report.move).toBe('e7e5');
  });

  it('ignores illegal human moves and moves during the engine turn', () => {
    const state = run(createGame('w'), ready);
    expect(reduce(state, human('e2e5'))).toBe(state);
    const searching = run(createGame('b'), ready);
    expect(reduce(searching, human('e7e5'))).toBe(searching);
  });

  it('drops stale engine replies, including those from before New Game', () => {
    const before = run(createGame('b'), ready);
    expect(reduce(before, reply(99, 'e2e4'))).toBe(before);
    const after = reduce(before, { type: 'newGame', human: 'b' });
    expect(requestIdOf(after)).toBe(2);
    expect(reduce(after, reply(1, 'e2e4'))).toBe(after);
  });

  it('turns an illegal engine move into an error and recovers after retry', () => {
    const failed = run(createGame('b'), ready, reply(1, 'e2e5'));
    expect(failed.engine.kind).toBe('error');
    expect(failed.sans).toEqual([]);
    expect(requestIdOf(run(failed, { type: 'retry' }, ready))).toBe(2);
  });

  it('ends on checkmate and stalemate', () => {
    const mated = run(createGame('w'), ready, human('f2f3'), reply(1, 'e7e5'), human('g2g4'), reply(2, 'd8h4'));
    expect(mated.turn).toEqual({ kind: 'over', result: { kind: 'checkmate', winner: 'b' } });
    if (mated.turn.kind === 'over') expect(resultScore(mated.turn.result)).toBe('0-1');
    const stalemate = run(createGame('w', ChessState.fromFen('k7/8/8/1Q6/8/8/8/7K w - - 0 1')), human('b5b6'));
    expect(stalemate.turn).toEqual({ kind: 'over', result: { kind: 'draw', reasons: ['stalemate'] } });
  });
});

describe('loading a game', () => {
  it('opens at the final position and steps back and forth through it', () => {
    const state = run(createGame(null), ready, { type: 'loadGame', position: LOADED, sans: SANS });
    expect(state.sans).toEqual(SANS);
    expect(state.turn.kind).toBe('paused');
    const back = run(state, undo, undo);
    expect(back.position.history()).toEqual(['e2e4']);
    expect(run(back, redo, redo).sans).toEqual(SANS);
  });

  it('ignores sans that do not match the history', () => {
    const state = createGame('w');
    expect(reduce(state, { type: 'loadGame', position: LOADED, sans: ['e4'] })).toBe(state);
  });
});

describe('analysis', () => {
  it('searches each position without playing, and lets the human move either side', () => {
    let state = run(createGame('both'), ready);
    expect(state.turn).toEqual({ kind: 'analysis', requestId: 1 });
    state = reduce(state, reply(1, 'e2e4'));
    expect(state.sans).toEqual([]);
    expect(state.analysis?.root).toBe(state.position);
    state = run(state, human('d2d4'), human('d7d5'));
    expect(state.sans).toEqual(['d4', 'd5']);
    expect(requestIdOf(state)).toBe(3);
  });

  it('goes to any ply of a loaded game and keeps the rest of it', () => {
    const state = run(createGame('both'), ready, { type: 'loadGame', position: LOADED, sans: SANS }, { type: 'goto', ply: 1 });
    expect(state.sans).toEqual(['e4']);
    expect(run(state, { type: 'goto', ply: 3 }).position.history()).toEqual(LOADED.history());
    for (const ply of [-1, 4, 1.5]) expect(reduce(state, { type: 'goto', ply })).toBe(state);
  });

  it('hands the position to the engine when switching to play', () => {
    const state = run(createGame('both'), ready, { type: 'loadGame', position: LOADED, sans: SANS }, { type: 'setHuman', human: 'w' });
    expect(state.turn.kind).toBe('engine');
  });
});

describe('engine vs engine', () => {
  it('waits for a step before each engine move', () => {
    const start = run(createGame(null), ready);
    expect(start.turn.kind).toBe('paused');
    const played = run(start, step, reply(1, 'e2e4'), step, reply(2, 'e7e5'));
    expect(played.sans).toEqual(['e4', 'e5']);
    expect(played.turn.kind).toBe('paused');
  });

  it('ignores steps during a search', () => {
    const searching = run(createGame(null), ready, step);
    expect(reduce(searching, step)).toBe(searching);
  });
});

describe('changing sides', () => {
  it('hands the side to move to the human, dropping the engine search', () => {
    const taken = run(createGame('b'), ready, { type: 'setHuman', human: 'w' });
    expect(taken.turn.kind).toBe('human');
    expect(reduce(taken, reply(1, 'e2e4'))).toBe(taken);
  });

  it('starts a search when the engine takes the side to move', () => {
    expect(requestIdOf(run(createGame('w'), ready, { type: 'setHuman', human: 'b' }))).toBe(1);
  });
});

describe('undo and redo', () => {
  it('takes back to the human move against the engine and replays both plies', () => {
    const played = run(createGame('w'), ready, human('e2e4'), reply(1, 'e7e5'));
    const back = reduce(played, undo);
    expect(back.sans).toEqual([]);
    expect(back.turn.kind).toBe('human');
    const again = reduce(back, redo);
    expect(again.sans).toEqual(['e4', 'e5']);
    expect(again.lastSearch).toBe(played.lastSearch);
  });

  it('drops a running search when undoing during the engine turn', () => {
    const state = run(createGame('w'), ready, human('e2e4'), undo);
    expect(state.turn.kind).toBe('human');
    expect(reduce(state, reply(1, 'e7e5'))).toBe(state);
  });

  it('forgets the take-back once a new move is played', () => {
    const state = run(createGame('w'), ready, human('e2e4'), reply(1, 'e7e5'), undo, human('d2d4'));
    expect(state.redo).toEqual([]);
    expect(reduce(state, redo)).toBe(state);
  });
});
