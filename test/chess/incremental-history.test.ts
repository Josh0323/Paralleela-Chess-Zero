// play() builds each state from its parent's FEN plus one move; these tests compare it with the old replay design,
// one chess.js instance that plays the whole game from startFen, on random games full of repetitions

import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import {
  ChessState,
  createRng,
  encodeClassical112,
  lc0HistoryFens,
  opponent,
  positionFens,
  type DrawReason,
  type GameStatus,
  type MoveId,
} from '../../src/index.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';

function replayStatus(game: Chess): GameStatus {
  if (game.isCheckmate()) return { kind: 'checkmate', winner: opponent(game.turn()) };
  const reasons: DrawReason[] = [];
  if (game.isStalemate()) reasons.push('stalemate');
  if (game.isInsufficientMaterial()) reasons.push('insufficient-material');
  if (game.isThreefoldRepetition()) reasons.push('threefold-repetition');
  if (game.isDrawByFiftyMoves()) reasons.push('fifty-move-rule');
  return reasons.length > 0 ? { kind: 'draw', reasons } : { kind: 'ongoing' };
}

const chessJsMove = (id: string): { from: string; to: string; promotion?: string } =>
  id.length === 5 ? { from: id.slice(0, 2), to: id.slice(2, 4), promotion: id.charAt(4) } : { from: id.slice(0, 2), to: id.slice(2, 4) };

// toEqual on 7,168 floats per ply would dominate the run time
function firstDifference(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) return 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return i;
  return -1;
}

// Reversing a quiet piece move two plies later makes repetitions and long fifty-move counters common
function nextMove(state: ChessState, played: readonly MoveId[], rng: () => number): MoveId {
  const moves = state.legalMoves();
  const r = rng();
  const undo = played.at(-2);
  if (r < 0.5 && undo !== undefined) {
    const reverse = state.findLegalMove(undo.slice(2, 4) + undo.slice(0, 2));
    if (reverse !== undefined && reverse.piece !== 'p' && !reverse.isCapture) return reverse.id;
  }
  const quiet = moves.filter((move) => move.piece !== 'p' && !move.isCapture);
  const pool = r < 0.85 && quiet.length > 0 ? quiet : moves;
  return pool[Math.floor(rng() * pool.length)]!.id;
}

function checkGame(start: ChessState, seed: number, plies: number): { repetitions: number; fiftyMove: number } {
  const rng = createRng(seed);
  const replay = new Chess(start.startFen);
  const fens = [replay.fen()];
  const played: MoveId[] = [];
  let state = start;
  const seen = { repetitions: 0, fiftyMove: 0 };
  for (let ply = 0; ply < plies && state.legalMoves().length > 0; ply++) {
    const move = nextMove(state, played, rng);
    state = state.play(move);
    replay.move(chessJsMove(move));
    played.push(move);
    fens.push(replay.fen());

    const status = replayStatus(replay);
    expect(state.fen()).toBe(replay.fen());
    expect(state.status()).toEqual(status);
    expect(state.legalMoveIds()).toEqual(replay.moves({ verbose: true }).map((m) => m.lan).sort());
    expect(state.history()).toEqual(played);
    expect(positionFens(state)).toEqual(fens);
    expect(firstDifference(encodeClassical112(lc0HistoryFens(state)), encodeClassical112(fens))).toBe(-1);
    if (ply % 10 === 0) expect(ChessState.fromSnapshot(state.snapshot()).status()).toEqual(status);

    if (status.kind === 'draw' && status.reasons.includes('threefold-repetition')) seen.repetitions++;
    if (status.kind === 'draw' && status.reasons.includes('fifty-move-rule')) seen.fiftyMove++;
  }
  return seen;
}

describe('incremental play() against a full replay', () => {
  it.each(PERFT_POSITIONS.map((position, i) => [position.name, position.fen, i] as const))(
    'agrees on random games from %s',
    (_name, fen, i) => {
      let repetitions = 0;
      for (let game = 0; game < 2; game++) repetitions += checkGame(ChessState.fromFen(fen), 565 + 10 * i + game, 120).repetitions;
      // Guards the generator: a suite that never repeats a position would not test the repetition chain
      expect(repetitions).toBeGreaterThan(0);
    },
  );

  it('agrees through the fifty-move rule from a start FEN with a high counter', () => {
    const seen = checkGame(ChessState.fromFen('4k3/8/8/8/8/8/8/R3K2R w KQ - 80 60'), 7, 60);
    expect(seen.fiftyMove).toBeGreaterThan(0);
  });

  // After d2d4 the e4 pawn is pinned, so chess.js hashes an en passant square that its FEN leaves out;
  // a FEN-based repetition count would call the third occurrence of the placement a repetition one cycle too early
  it('counts repetitions by chess.js hash when an en passant capture is pinned', () => {
    const start = ChessState.fromFen('1n2k3/8/8/8/4p3/8/3P4/1N2R2K w - - 0 1');
    const cycle = ['b8c6', 'b1c3', 'c6b8', 'c3b1'];
    const moves = ['d2d4', ...cycle, ...cycle, ...cycle];
    let state = start;
    const replay = new Chess(start.startFen);
    for (const move of moves) {
      state = state.play(move);
      replay.move(chessJsMove(move));
      expect(state.status()).toEqual(replayStatus(replay));
    }
    expect(state.status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
    expect(state.play('b8c6').play('b1c3').play('c6b8').play('c3b1').status()).toEqual({ kind: 'draw', reasons: ['threefold-repetition'] });
  });

  it('recentFens returns the last positions oldest first', () => {
    const state = ChessState.initial().play('e2e4').play('e7e5').play('g1f3');
    const all = positionFens(state);
    expect(all).toHaveLength(4);
    expect(state.recentFens(2)).toEqual(all.slice(2));
    expect(state.recentFens(10)).toEqual(all);
  });
});
