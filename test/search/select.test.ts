/**
 * PUCT scoring and selection
 *
 * score(s,a) = Q(s,a) + C · P(s,a) · √n / (1 + N(s,a)), with n = Σ_b N(s,b) (AGZ preprint p. 26)
 * Every expected number is derived in the comment above its test, using √2 = 1.4142135623730951, √3 = 1.7320508075688772, and √5 = 2.23606797749979
 * The derivations were cross-checked in Python, never by calling the function under test
 */

import { describe, expect, it } from 'vitest';

import {
  PMCTS_V4_TABLE1_PUCT,
  parentVisitCount,
  scorePuctEdges,
  selectPuctAction,
  type ActionEdge,
  type PuctOptions,
  type SearchErrorCode,
} from '../../src/index.js';
import { deepFreeze, edge, expectSearchError, id } from '../helpers/search.js';

const SQRT3 = 1.7320508075688772;

function constant(cPuct: number, unvisitedValue = 0): PuctOptions {
  return { exploration: { kind: 'constant', cPuct }, unvisitedValue };
}

/** Every ordering of a small array, used to prove the selection does not depend on input order */
function permutations<T>(items: readonly T[]): T[][] {
  if (items.length <= 1) return [items.slice()];
  return items.flatMap((item, i) => permutations([...items.slice(0, i), ...items.slice(i + 1)]).map((rest) => [item, ...rest]));
}

// Fixture 1 has unequal priors and visit counts, with n = 2 + 1 + 0 = 3
// e2e4: P = 0.5, N = 2, W = 0.5, so Q = 0.25 and U = 1.5 · 0.5 · √3 / 3 = 0.25√3 = 0.4330127018922193, giving 0.6830127018922194
// d2d4: P = 0.3, N = 1, W = −0.25, so Q = −0.25 and U = 1.5 · 0.3 · √3 / 2 = 0.225√3 = 0.3897114317029974, giving 0.1397114317029974
// g1f3: P = 0.2, N = 0, so Q = 0 (unvisitedValue) and U = 1.5 · 0.2 · √3 / 1 = 0.3√3 = 0.5196152422706632, giving 0.5196152422706632
const FIXTURE_1: readonly ActionEdge[] = [edge('e2e4', 0.5, 2, 0.5), edge('d2d4', 0.3, 1, -0.25), edge('g1f3', 0.2, 0, 0)];

describe('fixture 1: constant c_puct with unequal priors and visits', () => {
  it('computes each Q and U term by hand', () => {
    const scores = scorePuctEdges(FIXTURE_1, constant(1.5));
    expect(scores.map((s) => s.action)).toEqual(['e2e4', 'd2d4', 'g1f3']);
    expect(scores.map((s) => s.q)).toEqual([0.25, -0.25, 0]);
    expect(scores[0]!.u).toBeCloseTo(0.25 * SQRT3, 14);
    expect(scores[1]!.u).toBeCloseTo(0.225 * SQRT3, 14);
    expect(scores[2]!.u).toBeCloseTo(0.3 * SQRT3, 14);
    expect(scores[0]!.score).toBeCloseTo(0.6830127018922194, 14);
    expect(scores[1]!.score).toBeCloseTo(0.1397114317029974, 14);
    expect(scores[2]!.score).toBeCloseTo(0.5196152422706632, 14);
  });

  it('selects e2e4 and reports n = 3 and C = 1.5', () => {
    const selection = selectPuctAction(FIXTURE_1, constant(1.5));
    expect(selection.action).toBe('e2e4');
    expect(selection.index).toBe(0);
    expect(selection.parentVisits).toBe(3);
    expect(selection.coefficient).toBe(1.5);
  });

  // Raising c_puct to 4 scales every U by 4 / 1.5
  // e2e4: 0.25 + (2/3)√3 = 1.4047, d2d4: −0.25 + 0.6√3 = 0.7892, g1f3: 0.8√3 = 1.3856, so e2e4 still wins by a narrow margin
  // At c_puct = 5, e2e4: 0.25 + (5/6)√3 = 1.6934 and g1f3: √3 = 1.7321, so the unvisited edge overtakes it
  it('lets the unvisited edge overtake as c_puct grows', () => {
    expect(selectPuctAction(FIXTURE_1, constant(4)).action).toBe('e2e4');
    expect(selectPuctAction(FIXTURE_1, constant(5)).action).toBe('g1f3');
  });
});

describe('fixture 2: PMCTS v4 dynamic coefficient', () => {
  // C(3) = 1.25 + ln(1 + 4 / 19652) = 1.250203520912476, from exploration.test.ts
  // e2e4: 0.25 + C(3) · 0.5 · √3 / 3 = 0.6109026696703179
  // d2d4: −0.25 + C(3) · 0.3 · √3 / 2 = 0.07481240270328615
  // g1f3: C(3) · 0.2 · √3 = 0.4330832036043815
  it('scores fixture 1 with C(3)', () => {
    const options: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };
    const selection = selectPuctAction(FIXTURE_1, options);
    expect(selection.coefficient).toBeCloseTo(1.250203520912476, 14);
    expect(selection.scores[0]!.score).toBeCloseTo(0.6109026696703179, 14);
    expect(selection.scores[1]!.score).toBeCloseTo(0.07481240270328615, 14);
    expect(selection.scores[2]!.score).toBeCloseTo(0.4330832036043815, 14);
    expect(selection.action).toBe('e2e4');
  });

  // A constant c_puct = c_init = 1.25 gives e2e4 a score of 0.25 + 1.25 · 0.5 · √3 / 3 = 0.6108439182435161
  // The log term adds about 5.9e-5, so an implementation that drops it is detected
  it('differs from a constant coefficient equal to c_init', () => {
    const dynamic = scorePuctEdges(FIXTURE_1, { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 })[0]!.score;
    const fixed = scorePuctEdges(FIXTURE_1, constant(1.25))[0]!.score;
    expect(fixed).toBeCloseTo(0.6108439182435161, 14);
    expect(dynamic - fixed).toBeGreaterThan(5e-5);
  });
});

describe('fixture 3: first selection when every count is zero', () => {
  const fresh = [edge('a2a3', 0.1, 0, 0), edge('e2e4', 0.6, 0, 0), edge('d2d4', 0.3, 0, 0)];

  // n = 0, so √n = 0 and every U is exactly 0, and every Q is unvisitedValue, so all scores tie
  it('evaluates every bonus as exactly zero rather than altering the formula', () => {
    const scores = scorePuctEdges(fresh, constant(1.5));
    expect(scores.map((s) => s.u)).toEqual([0, 0, 0]);
    expect(scores.map((s) => s.score)).toEqual([0, 0, 0]);
  });

  it('selects the highest-prior action through the tie-break', () => {
    expect(selectPuctAction(fresh, constant(1.5)).action).toBe('e2e4');
    expect(selectPuctAction(fresh, { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 }).action).toBe('e2e4');
  });

  it('still selects the highest prior when unvisitedValue is nonzero, because all scores remain tied', () => {
    expect(selectPuctAction(fresh, constant(1.5, -0.5)).action).toBe('e2e4');
    expect(selectPuctAction(fresh, constant(1.5, 0.5)).action).toBe('e2e4');
  });
});

describe('fixture 4: deterministic tie-breaking', () => {
  // Both edges are unvisited with P = 0.5, so score and prior tie, and the smaller MoveId 'b1c3' < 'g1f3' wins
  it('breaks a full tie by the smaller MoveId', () => {
    expect(selectPuctAction([edge('g1f3', 0.5, 0, 0), edge('b1c3', 0.5, 0, 0)], constant(1)).action).toBe('b1c3');
  });

  // n = 0 + 2 + 2 = 4, so √n = 2, with c_puct = 1
  // a2a4: P = 0.25, N = 0, Q = 0, U = 0.25 · 2 / 1 = 0.5, giving 0.5
  // b2b4: P = 0.75, N = 2, W = 0, Q = 0, U = 0.75 · 2 / 3 = 0.5, giving 0.5
  // c2c4: P = 0, N = 2, W = −2, Q = −1, U = 0, giving −1
  // Both 0.5 values are exact in float64, so a2a4 and b2b4 tie exactly and the larger prior b2b4 wins over the smaller MoveId
  it('breaks an exact score tie by the larger prior before the MoveId', () => {
    const edges = [edge('a2a4', 0.25, 0, 0), edge('b2b4', 0.75, 2, 0), edge('c2c4', 0, 2, -2)];
    const selection = selectPuctAction(edges, constant(1));
    expect(selection.scores.map((s) => s.score)).toEqual([0.5, 0.5, -1]);
    expect(selection.action).toBe('b2b4');
  });

  it('returns the same action for every input ordering, with index tracking the input position', () => {
    const tied = [edge('g1f3', 0.25, 0, 0), edge('b1c3', 0.25, 0, 0), edge('e2e4', 0.25, 0, 0), edge('d2d4', 0.25, 0, 0)];
    for (const ordering of permutations(tied)) {
      const selection = selectPuctAction(ordering, constant(1));
      expect(selection.action).toBe('b1c3');
      expect(ordering[selection.index]!.action).toBe('b1c3');
    }
    for (const ordering of permutations(FIXTURE_1)) {
      const selection = selectPuctAction(ordering, constant(1.5));
      expect(selection.action).toBe('e2e4');
      expect(selection.scores.map((s) => s.action)).toEqual(ordering.map((e) => e.action));
    }
  });

  // A score larger by one ulp is not a tie, so selection must not round scores together
  it('does not treat scores one ulp apart as tied', () => {
    // Both edges have N = 1 and P = 0.5, so their U terms are equal and the order depends only on Q
    // Q values 0.5 and 0.5 + 2^-53 differ by one ulp below 1, and b-file sorts after a-file, so only exact comparison picks b2b3
    const nudged = 0.5 + 2 ** -53;
    const edges = [edge('a2a3', 0.5, 1, 0.5), edge('b2b3', 0.5, 1, nudged)];
    const selection = selectPuctAction(edges, constant(1));
    expect(selection.scores[1]!.score).toBeGreaterThan(selection.scores[0]!.score);
    expect(selection.action).toBe('b2b3');
  });
});

describe('fixture 5: parent visit total n = Σ_b N(s,b)', () => {
  // Fixture 5a: a2a3 has P = 0.2, N = 3, W = 1.5, so Q = 0.5, and h2h3 has P = 0.8, N = 1, W = −0.25, so Q = −0.25, with c_puct = 1
  // True n = 4: a2a3 = 0.5 + 0.2 · 2 / 4 = 0.6, h2h3 = −0.25 + 0.8 · 2 / 2 = 0.55, so a2a3 wins
  // Off by one at n = 5: a2a3 = 0.5 + 0.05√5 = 0.6118, h2h3 = −0.25 + 0.4√5 = 0.6444, so h2h3 would win
  it('uses n = Σ N and not Σ N + 1', () => {
    const edges = [edge('a2a3', 0.2, 3, 1.5), edge('h2h3', 0.8, 1, -0.25)];
    const selection = selectPuctAction(edges, constant(1));
    expect(selection.parentVisits).toBe(4);
    expect(selection.scores[0]!.score).toBeCloseTo(0.6, 15);
    expect(selection.scores[1]!.score).toBeCloseTo(0.55, 15);
    expect(selection.action).toBe('a2a3');
  });

  // Fixture 5b: as 5a but h2h3 has W = 0, so Q = 0
  // True n = 4: a2a3 = 0.6, h2h3 = 0.8, so h2h3 wins
  // With n = 2, the number of edges: a2a3 = 0.5 + 0.05√2 = 0.5707, h2h3 = 0.4√2 = 0.5657, so a2a3 would win
  it('uses n = Σ N and not the number of edges', () => {
    const edges = [edge('a2a3', 0.2, 3, 1.5), edge('h2h3', 0.8, 1, 0)];
    const selection = selectPuctAction(edges, constant(1));
    expect(selection.scores[1]!.score).toBeCloseTo(0.8, 15);
    expect(selection.action).toBe('h2h3');
  });
});

describe('fixture 5c: parentVisitCount on an empty array versus selection', () => {
  // The empty sum is 0, so the accounting helper returns 0, while selection rejects a state with no actions
  it('returns 0 for no edges, but scoring and selection reject the empty action set', () => {
    expect(parentVisitCount([])).toBe(0);
    expectSearchError(() => scorePuctEdges([], constant(1)), 'empty-action-set');
    expectSearchError(() => selectPuctAction([], constant(1)), 'empty-action-set');
  });
});

describe('fixture 15: finite results under extreme but valid coefficients', () => {
  // c_puct = 1e301, two edges with P = 0.5, N = 2^51, W = 0, so n = 2^52 and √n = 2^26 = 67108864
  // The earlier order C · P · √n = 1e301 · 0.5 · 2^26 ≈ 3.355e308 exceeded Number.MAX_VALUE ≈ 1.797e308 and became Infinity
  // The true bonus is U = 1e301 · 2^25 / (2^51 + 1) = 1e301 · 2^-26 / (1 + 2^-51) ≈ 1e301 · 1.4901161193847656e-8 = 1.4901161193847656e293
  // Both edges score exactly the same and have equal priors, so a2a3 wins by the smaller MoveId
  it('does not overflow an intermediate product when the bonus itself is representable', () => {
    const edges = [edge('a2a3', 0.5, 2 ** 51, 0), edge('h2h3', 0.5, 2 ** 51, 0)];
    const selection = selectPuctAction(edges, constant(1e301));
    const expected = 1.4901161193847656e293;
    for (const score of selection.scores) {
      expect(Number.isFinite(score.u)).toBe(true);
      expect(Math.abs(score.u / expected - 1)).toBeLessThan(1e-12);
      expect(score.score).toBe(score.u);
    }
    expect(selection.action).toBe('a2a3');
  });

  // c_puct = Number.MAX_VALUE, n = 1, and every factor P · √n / (1 + N) is at most 1, so every bonus is representable
  // e2e4: P = 0.5, N = 0, U = MAX · 0.5 = MAX / 2 exactly, score = 0 + MAX / 2
  // d2d4: P = 0.5, N = 1, W = 0, U = MAX · 0.25 = MAX / 4 exactly, score = 0 + MAX / 4
  it('accepts the largest finite coefficient when every bonus stays representable', () => {
    const edges = [edge('e2e4', 0.5, 0, 0), edge('d2d4', 0.5, 1, 0)];
    const selection = selectPuctAction(edges, constant(Number.MAX_VALUE));
    expect(selection.scores.map((s) => s.score)).toEqual([Number.MAX_VALUE / 2, Number.MAX_VALUE / 4]);
    expect(selection.action).toBe('e2e4');
  });

  // c_puct = Number.MAX_VALUE, n = 4, and e2e4 has P = 1, N = 0, so U = MAX · (1 · 2 / 1) = 2 · MAX, which float64 cannot represent
  it('rejects a bonus that genuinely exceeds the float64 range instead of returning Infinity', () => {
    const edges = [edge('e2e4', 1, 0, 0), edge('d2d4', 0, 4, 0)];
    expectSearchError(() => scorePuctEdges(edges, constant(Number.MAX_VALUE)), 'non-finite-result');
    expectSearchError(() => selectPuctAction(edges, constant(Number.MAX_VALUE)), 'non-finite-result');
  });

  // Dynamic schedule with c_base = Number.MIN_VALUE = 2^-1074 on fixture 1, where n = 3
  // (n + 1) / c_base = 2^1076 overflows, so C = 1.25 + ln 4 + 1074 · ln 2 = 1.25 + 1076 · 0.6931471805599453 = 747.0763662825012
  // g1f3 = 0.3464 · C beats e2e4 = 0.25 + 0.2887 · C whenever C > 0.25 / (0.2√3 − √3 / 6) ≈ 4.33, so g1f3 is selected
  it('keeps every score finite when the dynamic coefficient takes its overflow-safe branch', () => {
    const options: PuctOptions = { exploration: { kind: 'pmcts-dynamic', cInit: 1.25, cBase: Number.MIN_VALUE }, unvisitedValue: 0 };
    const selection = selectPuctAction(FIXTURE_1, options);
    expect(selection.coefficient).toBeCloseTo(747.0763662825012, 10);
    expect(selection.scores.every((s) => Number.isFinite(s.score))).toBe(true);
    expect(selection.action).toBe('g1f3');
  });
});

describe('fixture 10: zero-prior actions', () => {
  // e2e4: P = 1, N = 4, W = −2, Q = −0.5, U = 1 · 2 / 5 = 0.4, giving −0.1
  // a2a3: P = 0, N = 0, Q = unvisitedValue, U = 0
  // With unvisitedValue 0 the zero-prior edge scores 0 > −0.1 and is selected, which is the formula as written
  // With unvisitedValue −1 it scores −1 and e2e4 is selected
  const edges = [edge('e2e4', 1, 4, -2), edge('a2a3', 0, 0, 0)];

  it('gives a zero-prior edge no exploration bonus', () => {
    const scores = scorePuctEdges(edges, constant(1));
    expect(scores[1]!.u).toBe(0);
    expect(scores[0]!.score).toBeCloseTo(-0.1, 15);
  });

  it('can still select a zero-prior edge through Q when unvisitedValue exceeds a visited Q', () => {
    expect(selectPuctAction(edges, constant(1, 0)).action).toBe('a2a3');
    expect(selectPuctAction(edges, constant(1, -1)).action).toBe('e2e4');
  });

  it('never picks a zero-prior edge at the first selection', () => {
    expect(selectPuctAction([edge('a2a3', 0, 0, 0), edge('h2h3', 1, 0, 0)], constant(1)).action).toBe('h2h3');
  });
});

describe('fixture 11: one-action states', () => {
  it('selects the only action whether or not it has been visited', () => {
    expect(selectPuctAction([edge('e1e2', 1, 0, 0)], constant(1)).action).toBe('e1e2');
    // N = 5, W = −5: Q = −1, U = 2 · 1 · √5 / 6 = 0.7453559924999299, giving −0.2546440075000701
    const selection = selectPuctAction([edge('e1e2', 1, 5, -5)], constant(2));
    expect(selection.action).toBe('e1e2');
    expect(selection.scores[0]!.score).toBeCloseTo(-0.2546440075000701, 14);
  });
});

describe('fixture 12: invalid selection inputs', () => {
  const cases: readonly [string, () => unknown, SearchErrorCode][] = [
    ['an empty action set', () => selectPuctAction([], constant(1)), 'empty-action-set'],
    ['duplicate actions', () => selectPuctAction([edge('e2e4', 0.5, 0, 0), edge('e2e4', 0.5, 0, 0)], constant(1)), 'duplicate-action'],
    ['priors that do not sum to 1', () => selectPuctAction([edge('e2e4', 0.5, 0, 0), edge('d2d4', 0.4, 0, 0)], constant(1)), 'invalid-distribution'],
    ['a negative prior', () => selectPuctAction([edge('e2e4', -0.5, 0, 0), edge('d2d4', 1, 0, 0)], constant(1)), 'invalid-prior'],
    ['an inconsistent edge', () => selectPuctAction([edge('e2e4', 1, 0, 0.5)], constant(1)), 'inconsistent-statistics'],
    ['a fractional visit count', () => selectPuctAction([edge('e2e4', 1, 0.5, 0)], constant(1)), 'invalid-visit-count'],
    ['a NaN total value', () => selectPuctAction([edge('e2e4', 1, 1, Number.NaN)], constant(1)), 'invalid-number'],
    ['unvisitedValue outside [-1, 1]', () => selectPuctAction([edge('e2e4', 1, 0, 0)], constant(1, 1.5)), 'invalid-value'],
    ['a NaN unvisitedValue', () => selectPuctAction([edge('e2e4', 1, 0, 0)], constant(1, Number.NaN)), 'invalid-number'],
    ['a zero c_puct', () => selectPuctAction([edge('e2e4', 1, 0, 0)], constant(0)), 'invalid-exploration'],
    ['missing options', () => selectPuctAction([edge('e2e4', 1, 0, 0)], null as unknown as PuctOptions), 'invalid-exploration'],
    ['a missing stats object', () => selectPuctAction([{ action: id('e2e4') } as ActionEdge], constant(1)), 'inconsistent-statistics'],
  ];
  for (const [why, action, code] of cases) {
    it(`rejects ${why}`, () => {
      expectSearchError(action, code);
    });
  }
});

describe('fixture 14: purity', () => {
  it('does not mutate frozen edges or options and returns frozen results', () => {
    const edges = deepFreeze(FIXTURE_1.map((e) => ({ action: e.action, stats: { ...e.stats } })));
    const options = deepFreeze(constant(1.5));
    const snapshot = JSON.stringify({ edges, options });
    const selection = selectPuctAction(edges, options);
    expect(JSON.stringify({ edges, options })).toBe(snapshot);
    expect(Object.isFrozen(selection)).toBe(true);
    expect(Object.isFrozen(selection.scores)).toBe(true);
    expect(selection.scores.every((s) => Object.isFrozen(s))).toBe(true);
  });

  it('returns identical results on repeated calls', () => {
    expect(selectPuctAction(FIXTURE_1, constant(1.5))).toEqual(selectPuctAction(FIXTURE_1, constant(1.5)));
  });
});
