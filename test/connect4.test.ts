import { describe, expect, it } from 'vitest';
import { Connect4State, MUZERO_EXPLORATION, puctSearch, type Search, type SearchParams } from '../src/index.js';
import { createCpuPmctsSearch } from '../src/pmcts/search.js';
import { uniformEvaluator } from './helpers.js';

function perft(state: Connect4State, depth: number): number {
  if (depth === 0) return 1;
  let count = 0;
  for (const move of state.legalMoveIds()) count += perft(state.play(move), depth - 1);
  return count;
}

describe('Connect4State', () => {
  it('counts move sequences to depth 7', () => {
    // Nothing ends before ply 7, but 7 of the 6-ply sequences fill a column and leave six moves
    expect([1, 2, 3, 4, 5, 6, 7].map((depth) => perft(Connect4State.initial(), depth))).toEqual([7, 49, 343, 2401, 16807, 117649, 823536]);
  });

  it('drops a disc to the lowest empty row of its column', () => {
    const state = Connect4State.fromMoves('44');
    expect([state.cell(3, 0), state.cell(3, 1), state.cell(3, 2)]).toEqual(['w', 'b', null]);
    expect([state.sideToMove, state.ply, state.history()]).toEqual(['w', 2, ['4', '4']]);
  });

  it('ends at four in a row in every direction', () => {
    const wins: readonly [string, string][] = [
      ['1212121', 'w'],
      ['1122334', 'w'],
      ['12234334544', 'w'],
      ['76654554344', 'w'],
      ['12121232', 'b'],
    ];
    for (const [moves, winner] of wins) {
      const state = Connect4State.fromMoves(moves);
      expect(state.status(), moves).toEqual({ kind: 'win', winner });
      expect(state.legalMoveIds(), moves).toEqual([]);
      expect(Connect4State.fromMoves(moves.slice(0, -1)).status(), moves).toEqual({ kind: 'ongoing' });
    }
  });

  it('draws on a full board without four in a row', () => {
    let state = Connect4State.initial();
    for (const move of '111111222222533333344444455555666667777776') {
      expect(state.status().kind).toBe('ongoing');
      state = state.play(move);
    }
    expect(state.status()).toEqual({ kind: 'draw' });
    expect(state.legalMoveIds()).toEqual([]);
  });

  it('rejects malformed moves, full columns and moves after the end', () => {
    expect(() => Connect4State.initial().play('8')).toThrow(/Malformed/);
    expect(() => Connect4State.fromMoves('1111111')).toThrow(/full/);
    expect(() => Connect4State.fromMoves('12121213')).toThrow(/over/);
  });
});

describe('the searches on Connect 4', () => {
  // White has three on the bottom row, and only column 4 completes it
  const root = Connect4State.fromMoves('112233');
  const params: SearchParams = { nodes: 200, exploration: MUZERO_EXPLORATION, unvisitedValue: 0, seed: 565 };
  const searches: readonly [string, Search, SearchParams][] = [
    ['PUCT', puctSearch, params],
    ['batched PUCT', puctSearch, { ...params, batchSize: 8 }],
    ['PMCTS', createCpuPmctsSearch(), params],
  ];
  for (const [name, search, p] of searches) {
    it(`${name} plays the winning move`, async () => {
      const result = await search(root, p, uniformEvaluator);
      expect([result.stopReason, result.move]).toEqual(['budget', '4']);
    });
  }
});
