import { describe, expect, it } from 'vitest';

import { ChessState, LC0_POLICY_MOVES, LC0_POLICY_SIZE, lc0PolicyIndex } from '../../../src/index.js';
import { LC0_REFERENCE_POSITIONS } from '../../fixtures/lc0-reference.js';

const indexOf = (state: ChessState, id: string): number => {
  const move = state.findLegalMove(id);
  if (move === undefined) throw new Error(`${id} is not legal in ${state.fen()}`);
  return lc0PolicyIndex(move, state.sideToMove);
};

describe('LC0_POLICY_MOVES', () => {
  it('has 1858 distinct entries', () => {
    expect(LC0_POLICY_MOVES).toHaveLength(LC0_POLICY_SIZE);
    expect(new Set(LC0_POLICY_MOVES).size).toBe(LC0_POLICY_SIZE);
  });
});

describe('lc0PolicyIndex', () => {
  const castling = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');

  it('encodes castling as the king taking its own rook', () => {
    expect(indexOf(castling, 'e1g1')).toBe(LC0_POLICY_MOVES.indexOf('e1h1'));
    expect(indexOf(castling, 'e1c1')).toBe(LC0_POLICY_MOVES.indexOf('e1a1'));
    // e1g1 is also a valid table entry, which is why a castling bug does not fail on its own
    expect(indexOf(castling, 'e1g1')).not.toBe(LC0_POLICY_MOVES.indexOf('e1g1'));
  });

  it('mirrors black moves, including castling, to the side-to-move view', () => {
    const black = castling.play('a1b1');
    expect(indexOf(black, 'e8g8')).toBe(LC0_POLICY_MOVES.indexOf('e1h1'));
    expect(indexOf(black, 'e8c8')).toBe(LC0_POLICY_MOVES.indexOf('e1a1'));
    expect(indexOf(ChessState.initial().play('e2e4'), 'e7e5')).toBe(LC0_POLICY_MOVES.indexOf('e2e4'));
  });

  it('gives a knight promotion the plain move index and other promotions their suffix', () => {
    const white = ChessState.fromFen('1r5k/P7/8/8/8/8/6K1/8 w - - 0 1');
    expect(indexOf(white, 'a7a8n')).toBe(LC0_POLICY_MOVES.indexOf('a7a8'));
    expect(indexOf(white, 'a7b8q')).toBe(LC0_POLICY_MOVES.indexOf('a7b8q'));
    const black = ChessState.fromFen('8/6k1/8/8/8/8/p7/1R5K b - - 0 1');
    expect(indexOf(black, 'a2a1r')).toBe(LC0_POLICY_MOVES.indexOf('a7a8r'));
    expect(indexOf(black, 'a2b1n')).toBe(LC0_POLICY_MOVES.indexOf('a7b8'));
  });

  it('agrees with the index lc0 printed for every legal move of the reference positions', () => {
    for (const position of LC0_REFERENCE_POSITIONS) {
      const state = ChessState.fromSnapshot({ startFen: position.fen, moves: position.moves });
      const ours = state.legalMoves().map((move) => lc0PolicyIndex(move, state.sideToMove));
      expect(new Set(ours).size, position.name).toBe(ours.length);
      expect([...ours].sort((a, b) => a - b), position.name).toEqual(position.policy.map((entry) => entry.index));
    }
  });
});
