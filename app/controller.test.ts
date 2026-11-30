import { describe, expect, it } from 'vitest';

import { ChessState, toMoveId } from '../src/index.js';
import { createGame, reduce, resultScore, type EngineReport, type GameEvent, type GameState } from './controller';

function report(move: string): EngineReport {
  return { move: toMoveId(move), rootWdl: null, nodes: 1, children: [], stopReason: 'budget', timeMs: 1 };
}

function run(state: GameState, ...events: GameEvent[]): GameState {
  return events.reduce(reduce, state);
}

function requestIdOf(state: GameState): number | null {
  if (state.turn.kind !== 'engine' && state.turn.kind !== 'analysis') throw new Error(`expected engine turn, got ${state.turn.kind}`);
  return state.turn.requestId;
}

const ready: GameEvent = { type: 'engineReady' };

describe('turn order', () => {
  it('lets the human move while the engine is still loading', () => {
    const state = run(createGame('w'), { type: 'humanMove', move: 'e2e4' });
    expect(state.sans).toEqual(['e4']);
    expect(requestIdOf(state)).toBeNull();
    expect(requestIdOf(run(state, ready))).toBe(1);
  });

  it('starts with an engine request when the human plays black', () => {
    const state = createGame('b');
    expect(requestIdOf(state)).toBeNull();
    expect(requestIdOf(run(state, ready))).toBe(1);
  });

  it('alternates human and engine moves', () => {
    const state = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5') });
    expect(state.turn.kind).toBe('human');
    expect(state.sans).toEqual(['e4', 'e5']);
    expect(state.lastSearch?.report.move).toBe('e7e5');
    expect(state.lastSearch?.root.ply).toBe(1);
  });
});

describe('ignored input', () => {
  it('ignores human moves during the engine turn', () => {
    const state = run(createGame('b'), ready);
    expect(reduce(state, { type: 'humanMove', move: 'e7e5' })).toBe(state);
  });

  it('ignores illegal and malformed human moves', () => {
    const state = run(createGame('w'), ready);
    expect(reduce(state, { type: 'humanMove', move: 'e2e5' })).toBe(state);
    expect(reduce(state, { type: 'humanMove', move: 'zz' })).toBe(state);
  });

  it('drops an engine reply with a stale request id', () => {
    const state = run(createGame('b'), ready);
    expect(reduce(state, { type: 'engineMove', requestId: 99, report: report('e2e4') })).toBe(state);
  });

  it('drops the old request after New Game and never reuses its id', () => {
    const before = run(createGame('b'), ready);
    const after = reduce(before, { type: 'newGame', human: 'b' });
    expect(requestIdOf(after)).toBe(2);
    expect(reduce(after, { type: 'engineMove', requestId: 1, report: report('e2e4') })).toBe(after);
  });

  it('ignores a stale engine error', () => {
    const state = run(createGame('b'), ready);
    expect(reduce(state, { type: 'engineError', requestId: 99, message: 'old' })).toBe(state);
  });
});

describe('engine failures', () => {
  it('turns an illegal engine move into an error, then recovers with a new request after retry', () => {
    const failed = run(createGame('b'), ready, { type: 'engineMove', requestId: 1, report: report('e2e5') });
    expect(failed.engine.kind).toBe('error');
    expect(requestIdOf(failed)).toBeNull();
    expect(failed.sans).toEqual([]);

    const loading = reduce(failed, { type: 'retry' });
    expect(loading.engine.kind).toBe('loading');
    expect(requestIdOf(run(loading, ready))).toBe(2);
  });

  it('keeps the game and lets the human move after a crash on their turn', () => {
    const crashed = run(createGame('w'), ready, { type: 'engineError', message: 'worker died' });
    expect(crashed.engine).toEqual({ kind: 'error', message: 'worker died' });
    const moved = reduce(crashed, { type: 'humanMove', move: 'd2d4' });
    expect(requestIdOf(moved)).toBeNull();
  });

  it('ignores retry unless the engine is in error', () => {
    const state = run(createGame('w'), ready);
    expect(reduce(state, { type: 'retry' })).toBe(state);
  });
});

describe('game over', () => {
  it('ends on checkmate', () => {
    const state = run(
      createGame('w'),
      ready,
      { type: 'humanMove', move: 'f2f3' },
      { type: 'engineMove', requestId: 1, report: report('e7e5') },
      { type: 'humanMove', move: 'g2g4' },
      { type: 'engineMove', requestId: 2, report: report('d8h4') },
    );
    expect(state.turn).toEqual({ kind: 'over', result: { kind: 'checkmate', winner: 'b' } });
    if (state.turn.kind === 'over') expect(resultScore(state.turn.result)).toBe('0-1');
  });

  it('ends on stalemate', () => {
    const start = ChessState.fromFen('k7/8/8/1Q6/8/8/8/7K w - - 0 1');
    const state = run(createGame('w', start), { type: 'humanMove', move: 'b5b6' });
    expect(state.turn).toEqual({ kind: 'over', result: { kind: 'draw', reasons: ['stalemate'] } });
  });

  it('starts fresh on New Game, keeping the engine status', () => {
    const played = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('c7c5') });
    const fresh = reduce(played, { type: 'newGame', human: 'w' });
    expect(fresh.sans).toEqual([]);
    expect(fresh.lastSearch).toBeNull();
    expect(fresh.turn.kind).toBe('human');
    expect(fresh.engine.kind).toBe('ready');
  });
});

describe('loading a game', () => {
  const loaded = ChessState.initial().play('e2e4').play('e7e5').play('g1f3');
  const sans = ['e4', 'e5', 'Nf3'];

  it('opens at the final position, keeping the side setting, and steps back through the moves', () => {
    const state = run(createGame(null), ready, { type: 'loadGame', position: loaded, sans });
    expect(state.sans).toEqual(sans);
    expect(state.searches).toEqual([null, null, null]);
    expect(state.turn.kind).toBe('paused');
    const back = run(state, { type: 'undo' }, { type: 'undo' });
    expect(back.sans).toEqual(['e4']);
    expect(back.position.history()).toEqual(['e2e4']);
    expect(run(back, { type: 'redo' }, { type: 'redo' }).sans).toEqual(sans);
  });

  it('drops a running search when the human has the move, and starts one when the engine does', () => {
    const searching = run(createGame('b'), ready);
    expect(requestIdOf(searching)).toBe(1);
    expect(reduce(searching, { type: 'loadGame', position: loaded, sans }).turn.kind).toBe('human');
    const next = run(createGame('w'), ready, { type: 'loadGame', position: loaded, sans });
    expect(requestIdOf(next)).toBe(1);
    expect(next.lastSearch).toBeNull();
  });

  it('ignores sans that do not match the history', () => {
    const state = createGame('w');
    expect(reduce(state, { type: 'loadGame', position: loaded, sans: ['e4'] })).toBe(state);
  });
});

describe('analysis', () => {
  const loaded = ChessState.initial().play('e2e4').play('e7e5').play('g1f3');
  const sans = ['e4', 'e5', 'Nf3'];

  it('searches each position without playing, and lets the human move either side', () => {
    let state = run(createGame('both'), ready);
    expect(state.turn).toEqual({ kind: 'analysis', requestId: 1 });
    state = reduce(state, { type: 'engineMove', requestId: 1, report: report('e2e4') });
    expect(state.sans).toEqual([]);
    expect(state.analysis?.root).toBe(state.position);
    expect(state.turn).toEqual({ kind: 'analysis', requestId: null });
    state = run(state, { type: 'humanMove', move: 'd2d4' }, { type: 'humanMove', move: 'd7d5' });
    expect(state.sans).toEqual(['d4', 'd5']);
    expect(requestIdOf(state)).toBe(3);
  });

  it('drops an analysis of an earlier position, and moves while the engine searches', () => {
    let state = run(createGame('both'), ready, { type: 'humanMove', move: 'e2e4' });
    expect(requestIdOf(state)).toBe(2);
    state = reduce(state, { type: 'engineMove', requestId: 1, report: report('e2e4') });
    expect(state.analysis).toBeNull();
  });

  it('goes to any ply of a loaded game, keeping the rest of it, and follows it when its next move is played', () => {
    let state = run(createGame('both'), ready, { type: 'loadGame', position: loaded, sans }, { type: 'goto', ply: 1 });
    expect(state.sans).toEqual(['e4']);
    expect(state.position.sideToMove).toBe('b');
    expect(run(state, { type: 'goto', ply: 3 }).position.history()).toEqual(loaded.history());
    state = reduce(state, { type: 'humanMove', move: 'e7e5' });
    expect(state.sans).toEqual(['e4', 'e5']);
    expect(run(state, { type: 'redo' }).sans).toEqual(sans);
    state = reduce(state, { type: 'humanMove', move: 'b1c3' });
    expect(state.sans).toEqual(['e4', 'e5', 'Nc3']);
    expect(state.redo).toEqual([]);
  });

  it('ignores out-of-range plies', () => {
    const state = run(createGame('both'), { type: 'loadGame', position: loaded, sans });
    for (const ply of [-1, 3, 4, 1.5]) expect(reduce(state, { type: 'goto', ply })).toBe(state);
  });

  it('takes back one ply at a time', () => {
    const state = run(createGame('both'), { type: 'loadGame', position: loaded, sans }, { type: 'undo' });
    expect(state.sans).toEqual(['e4', 'e5']);
  });

  it('searches again after reanalyse or an engine reload, but not on a repeated ready', () => {
    let state = run(createGame('both'), ready, { type: 'engineMove', requestId: 1, report: report('e2e4') });
    expect(reduce(state, ready).turn).toEqual({ kind: 'analysis', requestId: null });
    state = reduce(state, { type: 'reanalyse' });
    expect(requestIdOf(state)).toBe(2);
    state = run(state, { type: 'engineMove', requestId: 2, report: report('e2e4') }, { type: 'engineLoading' }, ready);
    expect(requestIdOf(state)).toBe(3);
  });

  it('hands the position to the engine when switching to play', () => {
    const state = run(createGame('both'), ready, { type: 'loadGame', position: loaded, sans }, { type: 'setHuman', human: 'w' });
    expect(state.turn.kind).toBe('engine');
    expect(reduce(state, { type: 'setHuman', human: 'both' }).turn.kind).toBe('analysis');
  });
});

describe('engine vs engine', () => {
  const step: GameEvent = { type: 'step' };

  it('waits for a step before each engine move, for both sides', () => {
    const start = run(createGame(null), ready);
    expect(start.turn.kind).toBe('paused');
    const white = run(start, step, { type: 'engineMove', requestId: 1, report: report('e2e4') });
    expect(white.turn.kind).toBe('paused');
    const black = run(white, step, { type: 'engineMove', requestId: 2, report: report('e7e5') });
    expect(black.sans).toEqual(['e4', 'e5']);
    expect(black.turn.kind).toBe('paused');
  });

  it('queues a step taken while the engine loads', () => {
    const state = run(createGame(null), step);
    expect(requestIdOf(state)).toBeNull();
    expect(requestIdOf(run(state, ready))).toBe(1);
  });

  it('ignores steps during a search and human moves', () => {
    const searching = run(createGame(null), ready, step);
    expect(reduce(searching, step)).toBe(searching);
    const paused = run(createGame(null), ready);
    expect(reduce(paused, { type: 'humanMove', move: 'e2e4' })).toBe(paused);
  });

  it('ignores steps outside engine vs engine', () => {
    const state = run(createGame('w'), ready);
    expect(reduce(state, step)).toBe(state);
  });
});

describe('changing sides mid-game', () => {
  it('hands the side to move to the human, dropping the engine search', () => {
    const searching = run(createGame('b'), ready);
    expect(requestIdOf(searching)).toBe(1);
    const taken = reduce(searching, { type: 'setHuman', human: 'w' });
    expect(taken.turn.kind).toBe('human');
    expect(reduce(taken, { type: 'engineMove', requestId: 1, report: report('e2e4') })).toBe(taken);
  });

  it('starts a search when the engine takes the side to move', () => {
    const state = run(createGame('w'), ready, { type: 'setHuman', human: 'b' });
    expect(requestIdOf(state)).toBe(1);
  });

  it('keeps a running search when the engine still has the move', () => {
    const searching = run(createGame('b'), ready);
    const state = reduce(searching, { type: 'setHuman', human: null });
    expect(state.turn).toEqual(searching.turn);
    expect(run(state, { type: 'engineMove', requestId: 1, report: report('e2e4') }).turn.kind).toBe('paused');
  });

  it('pauses when switching to engine vs engine on the human move, and keeps the position', () => {
    const played = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5') });
    const state = reduce(played, { type: 'setHuman', human: null });
    expect(state.turn.kind).toBe('paused');
    expect(state.sans).toEqual(['e4', 'e5']);
  });

  it('only records the change once the game is over', () => {
    const over = run(createGame('w', ChessState.fromFen('k7/8/8/1Q6/8/8/8/7K w - - 0 1')), ready, { type: 'humanMove', move: 'b5b6' });
    const state = reduce(over, { type: 'setHuman', human: 'b' });
    expect(state.turn).toEqual(over.turn);
    expect(state.human).toBe('b');
  });
});

describe('undo', () => {
  const undo: GameEvent = { type: 'undo' };

  it('takes back one move in engine vs engine and pauses', () => {
    const played = run(createGame(null), ready, { type: 'step' }, { type: 'engineMove', requestId: 1, report: report('e2e4') });
    const state = reduce(played, undo);
    expect(state.sans).toEqual([]);
    expect(state.position.fen()).toBe(ChessState.initial().fen());
    expect(state.turn.kind).toBe('paused');
    expect(state.lastSearch).toBeNull();
  });

  it('goes back to the human move against the engine', () => {
    const played = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5') });
    const state = reduce(played, undo);
    expect(state.sans).toEqual([]);
    expect(state.turn.kind).toBe('human');
  });

  it('drops a running search when undoing during the engine turn', () => {
    const searching = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' });
    const state = reduce(searching, undo);
    expect(state.turn.kind).toBe('human');
    expect(reduce(state, { type: 'engineMove', requestId: 1, report: report('e7e5') })).toBe(state);
  });

  it('reopens a finished game and ignores an empty history', () => {
    const fresh = run(createGame('w'), ready);
    expect(reduce(fresh, undo)).toBe(fresh);
    const mated = run(createGame(null), ready, ...['f2f3', 'e7e5', 'g2g4', 'd8h4'].flatMap((move, i): GameEvent[] => [{ type: 'step' }, { type: 'engineMove', requestId: i + 1, report: report(move) }]));
    expect(mated.turn.kind).toBe('over');
    expect(reduce(mated, undo).turn.kind).toBe('paused');
  });
});

describe('redo', () => {
  const undo: GameEvent = { type: 'undo' };
  const redo: GameEvent = { type: 'redo' };
  const step: GameEvent = { type: 'step' };

  it('returns to the same position and engine stats after taking back', () => {
    const played = run(createGame(null), ready, step, { type: 'engineMove', requestId: 1, report: report('e2e4') }, step, {
      type: 'engineMove',
      requestId: 2,
      report: report('e7e5'),
    });
    const back = run(played, undo, undo);
    expect(back.sans).toEqual([]);
    expect(back.lastSearch).toBeNull();
    const once = reduce(back, redo);
    expect(once.sans).toEqual(['e4']);
    expect(once.lastSearch?.report.move).toBe('e2e4');
    const again = reduce(once, redo);
    expect(again.position.fen()).toBe(played.position.fen());
    expect(again.lastSearch).toBe(played.lastSearch);
    expect(again.turn.kind).toBe('paused');
    expect(reduce(again, redo)).toBe(again);
  });

  it('replays both plies of a take-back against the engine and returns to the human move', () => {
    const played = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5') });
    const state = run(played, undo, redo);
    expect(state.sans).toEqual(['e4', 'e5']);
    expect(state.turn.kind).toBe('human');
    expect(state.lastSearch).toBe(played.lastSearch);
  });

  it('restores the last engine search when taking back a human move', () => {
    const played = run(createGame('b'), ready, { type: 'engineMove', requestId: 1, report: report('e2e4') }, { type: 'humanMove', move: 'e7e5' });
    const state = run(played, { type: 'setHuman', human: null }, undo);
    expect(state.sans).toEqual(['e4']);
    expect(state.lastSearch?.report.move).toBe('e2e4');
  });

  it('forgets the take-back once a new move is played', () => {
    const played = run(createGame('w'), ready, { type: 'humanMove', move: 'e2e4' }, { type: 'engineMove', requestId: 1, report: report('e7e5') });
    const state = run(played, undo, { type: 'humanMove', move: 'd2d4' });
    expect(state.redo).toEqual([]);
    expect(reduce(state, redo)).toBe(state);
  });
});
