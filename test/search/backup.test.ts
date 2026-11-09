/**
 * Value perspective, terminal values, and alternating-sign backup
 *
 * Convention: a leaf value v is from the perspective of the player to move at the leaf
 * Edge (s_t, a_t) stores values from the perspective of the player to move at s_t
 * Chess alternates players every ply, so on a path of L edges, edge t receives (−1)^(L−t) · v
 * The edge directly above the leaf therefore always receives −v, and the signs alternate toward the root
 * All values below are dyadic or simple decimals whose negation is exact, so results are compared with toBe
 */

import { describe, expect, it } from 'vitest';

import {
  ChessState,
  backupPath,
  initialEdgeStats,
  meanActionValue,
  terminalValue,
  valueForPlayer,
  type EdgeStats,
  type PathEdge,
  type PerspectiveValue,
  type SearchErrorCode,
} from '../../src/index.js';
import { playAll } from '../helpers/assertions.js';
import { deepFreeze, expectSearchError } from '../helpers/search.js';

function fresh(player: 'w' | 'b', prior = 1): PathEdge {
  return { stats: initialEdgeStats(prior), player };
}

function totals(stats: readonly EdgeStats[]): number[] {
  return stats.map((s) => s.totalValue);
}

describe('fixtures 6–8: one-edge backup', () => {
  // White moves from s_0 to the leaf s_1, where black is to move
  // A leaf value of +0.6 for black is −0.6 for white, so the white edge receives W = −0.6 and Q = −0.6
  it('fixture 6: negates a positive leaf value onto the parent edge', () => {
    const [stats] = backupPath([fresh('w')], { value: 0.6, player: 'b' });
    expect(stats).toEqual({ prior: 1, visits: 1, totalValue: -0.6 });
    expect(meanActionValue(stats!)).toBe(-0.6);
  });

  // A leaf value of −0.6 for black is +0.6 for white
  it('fixture 7: negates a negative leaf value onto the parent edge', () => {
    const [stats] = backupPath([fresh('w')], { value: -0.6, player: 'b' });
    expect(stats!.totalValue).toBe(0.6);
  });

  // A draw is 0 for both players, and the stored total must be +0 so later sums and Object.is checks are unaffected
  it('fixture 8: backs up a draw as zero, still counting the visit', () => {
    const [stats] = backupPath([{ stats: { prior: 0.5, visits: 2, totalValue: 0.5 }, player: 'b' }], { value: 0, player: 'w' });
    expect(stats).toEqual({ prior: 0.5, visits: 3, totalValue: 0.5 });
    const [fromZero] = backupPath([fresh('b')], { value: 0, player: 'w' });
    expect(Object.is(fromZero!.totalValue, 0)).toBe(true);
  });
});

describe('fixture 9: alternating signs across paths of several depths', () => {
  // L = 2 with players w → b → leaf w, and v = +0.75 for white
  // Edge 0 (w) has the leaf player's perspective and receives +0.75, while edge 1 (b) receives −0.75
  // From fresh edges each ends at N = 1, so Q = W / 1 equals the received value
  it('depth 2 from fresh edges, asserting N, W, and Q for both edges', () => {
    const [edge0, edge1] = backupPath([fresh('w'), fresh('b')], { value: 0.75, player: 'w' });
    expect(edge0).toEqual({ prior: 1, visits: 1, totalValue: 0.75 });
    expect(edge1).toEqual({ prior: 1, visits: 1, totalValue: -0.75 });
    expect(meanActionValue(edge0!)).toBe(0.75);
    expect(meanActionValue(edge1!)).toBe(-0.75);
  });

  // Same path and leaf, but the edges already hold earlier backups
  // Edge 0 (w): N 3 → 4, W 0.5 + 0.75 = 1.25, Q = 1.25 / 4 = 0.3125
  // Edge 1 (b): N 1 → 2, W −0.25 − 0.75 = −1, Q = −1 / 2 = −0.5
  // A missing inversion would give edge 1 W = 0.5 and Q = 0.25, and an extra visit would give edge 0 Q = 1.25 / 5 = 0.25
  it('depth 2 from accumulated edges, asserting N, W, and Q for both edges', () => {
    const [edge0, edge1] = backupPath(
      [
        { stats: { prior: 0.5, visits: 3, totalValue: 0.5 }, player: 'w' },
        { stats: { prior: 0.25, visits: 1, totalValue: -0.25 }, player: 'b' },
      ],
      { value: 0.75, player: 'w' },
    );
    expect(edge0).toEqual({ prior: 0.5, visits: 4, totalValue: 1.25 });
    expect(edge1).toEqual({ prior: 0.25, visits: 2, totalValue: -1 });
    expect(meanActionValue(edge0!)).toBe(0.3125);
    expect(meanActionValue(edge1!)).toBe(-0.5);
  });

  // L = 3 with players w → b → w → leaf b, and v = +0.5 for black
  // Edge 0 (w) receives −0.5, edge 1 (b) +0.5, and edge 2 (w) −0.5
  it('depth 3', () => {
    const result = backupPath([fresh('w'), fresh('b'), fresh('w')], { value: 0.5, player: 'b' });
    expect(totals(result)).toEqual([-0.5, 0.5, -0.5]);
  });

  // L = 4 starting with black to move: b → w → b → w → leaf b, and v = −0.25 for black
  // Edges 0 and 2 (b) receive −0.25, while edges 1 and 3 (w) receive +0.25
  it('depth 4 starting from black', () => {
    const result = backupPath([fresh('b'), fresh('w'), fresh('b'), fresh('w')], { value: -0.25, player: 'b' });
    expect(totals(result)).toEqual([-0.25, 0.25, -0.25, 0.25]);
  });

  // A missing inversion would give every edge +v, and a doubled inversion at each level would give the same
  // Both would make the edge above the leaf store +v, so this checks that edge explicitly at several depths
  it('always gives the edge above the leaf −v and the grandparent edge +v', () => {
    for (const depth of [1, 2, 3, 5, 8]) {
      const players = Array.from({ length: depth }, (_, t) => (t % 2 === 0 ? 'w' : 'b') as 'w' | 'b');
      const leafPlayer = depth % 2 === 0 ? 'w' : 'b';
      const result = backupPath(players.map((p) => fresh(p)), { value: 0.5, player: leafPlayer });
      expect(result[depth - 1]!.totalValue).toBe(-0.5);
      if (depth >= 2) expect(result[depth - 2]!.totalValue).toBe(0.5);
      expect(result.every((s) => s.visits === 1)).toBe(true);
    }
  });

  // Edge e is shared by two simulations: one of length 1 from the root and one of length 2 through e
  // Simulation 1 has v = +0.5 for black at s_1, so e (w) gets −0.5
  // Simulation 2 has v = +0.25 for white at s_2, so e (w) gets +0.25 and the child edge (b) gets −0.25
  // e ends at N = 2, W = −0.25, Q = −0.125
  it('accumulates backups of different depths through a shared edge', () => {
    const [afterFirst] = backupPath([fresh('w')], { value: 0.5, player: 'b' });
    const [shared, child] = backupPath([{ stats: afterFirst!, player: 'w' }, fresh('b')], { value: 0.25, player: 'w' });
    expect(shared).toEqual({ prior: 1, visits: 2, totalValue: -0.25 });
    expect(meanActionValue(shared!)).toBe(-0.125);
    expect(child).toEqual({ prior: 1, visits: 1, totalValue: -0.25 });
  });
});

describe('terminal values', () => {
  it('scores checkmate as −1 for the checkmated side to move', () => {
    expect(terminalValue({ kind: 'checkmate', winner: 'w' }, 'b')).toEqual({ value: -1, player: 'b' });
    expect(terminalValue({ kind: 'checkmate', winner: 'b' }, 'w')).toEqual({ value: -1, player: 'w' });
  });

  it('scores every draw reason as exactly +0', () => {
    for (const reason of ['stalemate', 'insufficient-material', 'threefold-repetition', 'fifty-move-rule'] as const) {
      const value = terminalValue({ kind: 'draw', reasons: [reason] }, 'w');
      expect(Object.is(value.value, 0)).toBe(true);
    }
  });

  it('rejects ongoing positions and a winner who is also to move', () => {
    expectSearchError(() => terminalValue({ kind: 'ongoing' }, 'w'), 'not-terminal');
    expectSearchError(() => terminalValue({ kind: 'checkmate', winner: 'w' }, 'w'), 'ambiguous-perspective');
    expectSearchError(() => terminalValue({ kind: 'draw', reasons: ['stalemate'] }, 'x' as 'w'), 'ambiguous-perspective');
  });

  // Fool's mate through the Stage 0 adapter: f2f3 (w), e7e5 (b), g2g4 (w), d8h4 (b) mates, and white is to move at the leaf
  // The leaf value is −1 for white, so the white edges receive −1 and the black edges receive +1
  // Black's mating move d8h4 therefore has Q = +1 from black's perspective, as it should
  it('backs up a real checkmate found by the chess adapter without any evaluator call', () => {
    const moves = ['f2f3', 'e7e5', 'g2g4', 'd8h4'];
    let state = ChessState.initial();
    const path: PathEdge[] = [];
    for (const move of moves) {
      path.push({ stats: initialEdgeStats(0.5), player: state.sideToMove });
      state = state.play(move);
    }
    expect(state.fen()).toBe(playAll(ChessState.initial(), moves).fen());
    const leaf = terminalValue(state.status(), state.sideToMove);
    expect(leaf).toEqual({ value: -1, player: 'w' });
    expect(totals(backupPath(path, leaf))).toEqual([-1, 1, -1, 1]);
  });

  // Stalemate from terminal.test.ts: white plays f1f7 and black, to move, has no legal move and is not in check
  it('backs up a real stalemate as zero on both edges', () => {
    const before = ChessState.fromFen('7k/8/6K1/8/8/8/8/5Q2 w - - 0 1');
    const after = before.play('f1f7');
    const leaf = terminalValue(after.status(), after.sideToMove);
    const result = backupPath([{ stats: initialEdgeStats(1), player: before.sideToMove }], leaf);
    expect(result[0]).toEqual({ prior: 1, visits: 1, totalValue: 0 });
  });
});

describe('valueForPlayer', () => {
  it('keeps the value for the same player and negates it for the opponent', () => {
    expect(valueForPlayer({ value: 0.3, player: 'w' }, 'w')).toBe(0.3);
    expect(valueForPlayer({ value: 0.3, player: 'w' }, 'b')).toBe(-0.3);
    expect(Object.is(valueForPlayer({ value: 0, player: 'w' }, 'b'), 0)).toBe(true);
  });
});

describe('invalid backup inputs', () => {
  const cases: readonly [string, () => unknown, SearchErrorCode][] = [
    ['an empty path', () => backupPath([], { value: 0, player: 'w' }), 'empty-path'],
    ['non-alternating players on the path', () => backupPath([fresh('w'), fresh('w')], { value: 0, player: 'b' }), 'ambiguous-perspective'],
    ['a leaf player equal to the last edge player', () => backupPath([fresh('w')], { value: 0.5, player: 'w' }), 'ambiguous-perspective'],
    ['a leaf without a player', () => backupPath([fresh('w')], { value: 0.5 } as PerspectiveValue), 'ambiguous-perspective'],
    ['an invalid edge player', () => backupPath([{ stats: initialEdgeStats(1), player: 'white' as 'w' }], { value: 0, player: 'b' }), 'ambiguous-perspective'],
    ['a leaf value above 1', () => backupPath([fresh('w')], { value: 1.5, player: 'b' }), 'invalid-value'],
    ['a NaN leaf value', () => backupPath([fresh('w')], { value: Number.NaN, player: 'b' }), 'invalid-number'],
    ['inconsistent edge statistics', () => backupPath([{ stats: { prior: 1, visits: 0, totalValue: 1 }, player: 'w' }], { value: 0, player: 'b' }), 'inconsistent-statistics'],
  ];
  for (const [why, action, code] of cases) {
    it(`rejects ${why}`, () => {
      expectSearchError(action, code);
    });
  }

  // Validation runs before any update, so a bad edge late in the path cannot leave earlier edges half-updated
  it('validates the whole path before producing any output', () => {
    const path = deepFreeze([fresh('w'), { stats: { prior: 1, visits: -1, totalValue: 0 }, player: 'b' as const }]);
    expectSearchError(() => backupPath(path, { value: 0.5, player: 'w' }), 'invalid-visit-count');
  });
});

describe('fixture 14: purity of backup', () => {
  it('does not mutate the path or the leaf and returns new frozen statistics', () => {
    const path = deepFreeze([
      { stats: { prior: 0.5, visits: 3, totalValue: 1 }, player: 'w' as const },
      { stats: { prior: 0.25, visits: 1, totalValue: -0.5 }, player: 'b' as const },
    ]);
    const leaf = deepFreeze({ value: 0.5, player: 'w' as const });
    const snapshot = JSON.stringify({ path, leaf });
    const result = backupPath(path, leaf);
    expect(JSON.stringify({ path, leaf })).toBe(snapshot);
    expect(result[0]).not.toBe(path[0]!.stats);
    expect(Object.isFrozen(result)).toBe(true);
    expect(result.every((s) => Object.isFrozen(s))).toBe(true);
    // Edge 0 (w) has the leaf perspective: W = 1 + 0.5 = 1.5, N = 4
    // Edge 1 (b) is the opponent: W = −0.5 − 0.5 = −1, N = 2
    expect(result).toEqual([
      { prior: 0.5, visits: 4, totalValue: 1.5 },
      { prior: 0.25, visits: 2, totalValue: -1 },
    ]);
  });
});
