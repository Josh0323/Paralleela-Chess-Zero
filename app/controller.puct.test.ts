/**
 * The game controller and report mapping driven by real serial CPU PUCT results on the placeholder UniformEvaluator
 * Each engine turn runs createSerialPuctSearch on exactly the snapshot and parameters app/game.ts would send,
 * then feeds the result back as the engineMove event the worker host would deliver
 */

import { describe, expect, it } from 'vitest';

import { ChessState, PMCTS_V4_TABLE1_PUCT, UniformEvaluator, createSerialPuctSearch } from '../src/index.js';
import type { SearchParams } from '../src/engine/contract.js';
import { createGame, reduce, type EngineReport, type GameEvent, type GameState } from './controller';
import { arrowMoves, topMoves, wdlForWhite } from './report';

const search = createSerialPuctSearch();
const evaluator = new UniformEvaluator();

// The parameters app/game.ts sends; the UI's default budget is 100 nodes
function params(nodes = 100): SearchParams {
  return { algorithm: 'puct', backend: 'cpu', nodes, exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0, moveTemperature: 0, seed: 1 };
}

function pendingRequest(state: GameState): number {
  if (state.turn.kind !== 'engine' || state.turn.requestId === null) throw new Error(`no pending engine request: ${JSON.stringify(state.turn)}`);
  return state.turn.requestId;
}

/** Runs the search for the pending request and returns the event the host would deliver */
async function engineReply(state: GameState, nodes = 100): Promise<Extract<GameEvent, { type: 'engineMove' }>> {
  const requestId = pendingRequest(state);
  const begin = performance.now();
  const result = await search(state.position.snapshot(), params(nodes), evaluator);
  const report: EngineReport = { ...result, timeMs: performance.now() - begin };
  return { type: 'engineMove', requestId, report };
}

/** Plays `plies` half-moves: the human always plays its first legal move id, the engine plays PUCT */
async function playGame(human: 'w' | 'b', plies: number, start?: ChessState): Promise<{ state: GameState; requestIds: number[] }> {
  let state = reduce(createGame(human, start), { type: 'engineReady' });
  const requestIds: number[] = [];
  for (let ply = 0; ply < plies && state.turn.kind !== 'over'; ply++) {
    const before = state;
    if (state.turn.kind === 'human') {
      state = reduce(state, { type: 'humanMove', move: state.position.legalMoveIds()[0]! });
    } else {
      const reply = await engineReply(state);
      requestIds.push(reply.requestId);
      expect(before.position.legalMoveIds()).toContain(reply.report.move);
      state = reduce(state, reply);
      expect(state.lastSearch?.root).toBe(before.position);
      expect(state.lastSearch?.report).toBe(reply.report);
    }
    expect(state.position.ply).toBe(before.position.ply + 1);
  }
  return { state, requestIds };
}

describe('controller with the CPU PUCT engine', () => {
  it('plays a game of legal engine moves with fresh request ids, preserving the full history', async () => {
    const { state, requestIds } = await playGame('b', 12);
    expect(state.sans).toHaveLength(12);
    expect(requestIds).toEqual([1, 2, 3, 4, 5, 6]);
    expect(state.turn.kind).toBe('engine');

    // The snapshot the next search receives replays to the same position, with the move history intact
    const replayed = ChessState.fromSnapshot(state.position.snapshot());
    expect(replayed.fen()).toBe(state.position.fen());
    expect(replayed.ply).toBe(12);
  });

  it('is deterministic: the same game is replayed move for move', async () => {
    const first = await playGame('w', 10);
    const second = await playGame('w', 10);
    expect(second.state.sans).toEqual(first.state.sans);
  });

  it('delivers checkmate and ends the game without requesting another search', async () => {
    // After 1. f3 e5, the human plays 2. g4 and the engine finds 2... Qh4#
    const start = ChessState.fromFen('rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2');
    let state = reduce(createGame('w', start), { type: 'engineReady' });
    state = reduce(state, { type: 'humanMove', move: 'g2g4' });
    const reply = await engineReply(state);
    expect(reply.report.move).toBe('d8h4');
    state = reduce(state, reply);
    expect(state.sans).toEqual(['g4', 'Qh4#']);
    expect(state.turn).toEqual({ kind: 'over', result: { kind: 'checkmate', winner: 'b' } });
    // A late duplicate of the same result cannot move a finished game
    expect(reduce(state, reply)).toBe(state);
  });

  it('answers a forced position with its only legal move', async () => {
    const start = ChessState.fromFen('k7/8/8/8/8/8/1q6/K7 w - - 0 1');
    const state = reduce(createGame('b', start), { type: 'engineReady' });
    const reply = await engineReply(state);
    expect(reply.report.stopReason).toBe('only-move');
    expect(reduce(state, reply).sans).toEqual(['Kxb2']);
  });
});

describe('stale CPU PUCT results never apply', () => {
  it('drops a result for a request replaced by New Game', async () => {
    const searching = reduce(createGame('b'), { type: 'engineReady' });
    const stale = await engineReply(searching);
    const restarted = reduce(searching, { type: 'newGame', human: 'b' });
    expect(pendingRequest(restarted)).toBe(2);
    expect(reduce(restarted, stale)).toBe(restarted);
  });

  it('drops a result that arrives after resignation', async () => {
    const searching = reduce(createGame('b'), { type: 'engineReady' });
    const stale = await engineReply(searching);
    const resigned = reduce(searching, { type: 'resign' });
    expect(reduce(resigned, stale)).toBe(resigned);
  });

  it('drops a result for a request cancelled by an engine restart, and searches again under a new id', async () => {
    const searching = reduce(createGame('b'), { type: 'engineReady' });
    const stale = await engineReply(searching);
    const reloading = reduce(searching, { type: 'engineLoading' });
    expect(reduce(reloading, stale)).toBe(reloading);
    const ready = reduce(reloading, { type: 'engineReady' });
    expect(pendingRequest(ready)).toBe(2);
    expect(reduce(ready, stale)).toBe(ready);
  });

  it('drops an aborted partial result that carries an old request id', async () => {
    const searching = reduce(createGame('b'), { type: 'engineReady' });
    const result = await search(searching.position.snapshot(), params(800), evaluator, { signal: { aborted: true } });
    expect(result.stopReason).toBe('aborted');
    const restarted = reduce(searching, { type: 'newGame', human: 'b' });
    expect(reduce(restarted, { type: 'engineMove', requestId: 1, report: { ...result, timeMs: 1 } })).toBe(restarted);
  });
});

describe('the engine info panel reads CPU PUCT reports unchanged', () => {
  it('maps visits, Q, priors, W/D/L and arrows from a real report', async () => {
    const searching = reduce(createGame('b'), { type: 'engineReady' });
    const reply = await engineReply(searching);
    const { report } = reply;
    const played = reduce(searching, reply);

    const top = topMoves(searching.position, report);
    expect(top).toHaveLength(3);
    expect(top[0]!.move).toBe(report.move);
    const total = report.children.reduce((sum, child) => sum + child.visits, 0);
    expect(total).toBe(report.nodes);
    expect(top[0]!.share).toBe(report.children[0]!.visits / total);
    for (const move of top) {
      expect(searching.position.findLegalMove(move.move)?.san).toBe(move.san);
      expect(move.prior).toBeCloseTo(1 / 20);
    }

    // UniformEvaluator's placeholder WDL, shown from White's side
    expect(report.rootWdl).toEqual({ w: 0.5, d: 0, l: 0.5 });
    expect(wdlForWhite(report.rootWdl!, 'w')).toEqual({ white: 0.5, draw: 0, black: 0.5 });

    const arrows = arrowMoves(played);
    expect(arrows[0]).toEqual({ from: report.move.slice(0, 2), to: report.move.slice(2, 4), best: true });
  });
});
