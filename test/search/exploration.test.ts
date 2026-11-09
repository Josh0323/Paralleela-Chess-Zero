/**
 * Exploration coefficients: AGZ constant c_puct and the PMCTS v4 Eq. (54) dynamic schedule
 *
 * Dynamic expectations are derived from series expansions written beside each test, not from the function under test
 * They were also cross-checked independently in Python with math.log and math.log1p
 */

import { describe, expect, it } from 'vitest';

import {
  PMCTS_V4_TABLE1_PUCT,
  explorationCoefficient,
  type ExplorationSchedule,
  type SearchErrorCode,
} from '../../src/index.js';
import { expectSearchError } from '../helpers/search.js';

describe('constant schedule (AGZ c_puct)', () => {
  it('returns c_puct for every parent count', () => {
    const schedule: ExplorationSchedule = { kind: 'constant', cPuct: 1.5 };
    for (const n of [0, 1, 3, 1000, 2 ** 40]) {
      expect(explorationCoefficient(schedule, n)).toBe(1.5);
    }
  });
});

describe('PMCTS v4 dynamic schedule', () => {
  it('records the Table 1 values verbatim', () => {
    expect(PMCTS_V4_TABLE1_PUCT).toEqual({ kind: 'pmcts-dynamic', cInit: 1.25, cBase: 19652 });
    expect(Object.isFrozen(PMCTS_V4_TABLE1_PUCT)).toBe(true);
  });

  // C(0) = 1.25 + ln(19653 / 19652) = 1.25 + ln(1 + x) with x = 1 / 19652 = 5.0885406e-5
  // ln(1 + x) = x − x²/2 + x³/3 − … = 5.0885406e-5 − 1.2947e-9 + 4.4e-14 = 5.0884111e-5
  // C(0) = 1.2500508841114…
  it('evaluates C(0) slightly above c_init', () => {
    expect(explorationCoefficient(PMCTS_V4_TABLE1_PUCT, 0)).toBeCloseTo(1.250050884111447, 14);
  });

  // C(3) = 1.25 + ln(1 + 4 / 19652), with y = 2.03541624e-4 and ln(1 + y) = y − y²/2 + y³/3 = 2.0352091e-4
  it('evaluates C(3)', () => {
    expect(explorationCoefficient(PMCTS_V4_TABLE1_PUCT, 3)).toBeCloseTo(1.250203520912476, 14);
  });

  // C(19652) = 1.25 + ln((2 · 19652 + 1) / 19652) = 1.25 + ln 2 + ln(1 + 1 / 39304)
  // = 1.25 + 0.6931471805599453 + 2.5442236e-5 = 1.943172622939318
  it('evaluates C(c_base) as c_init + ln 2 plus a small correction', () => {
    expect(explorationCoefficient(PMCTS_V4_TABLE1_PUCT, 19652)).toBeCloseTo(1.943172622939318, 14);
  });

  it('is strictly increasing in the parent count', () => {
    const values = [0, 1, 10, 100, 10_000, 1_000_000].map((n) => explorationCoefficient(PMCTS_V4_TABLE1_PUCT, n));
    for (let i = 1; i < values.length; i++) {
      expect(values[i]!).toBeGreaterThan(values[i - 1]!);
    }
  });

  // With c_base = 1, C(n) = c_init + ln(n + 2), so C(0) = 1 + ln 2 and C(1) = 1 + ln 3 exactly
  it('uses the natural logarithm, as checked with a small c_base', () => {
    const schedule: ExplorationSchedule = { kind: 'pmcts-dynamic', cInit: 1, cBase: 1 };
    expect(explorationCoefficient(schedule, 0)).toBeCloseTo(1 + Math.LN2, 15);
    expect(explorationCoefficient(schedule, 1)).toBeCloseTo(1 + 1.0986122886681098, 15);
  });
});

describe('finite coefficients at float64 boundaries', () => {
  // c_base = 1e-308 and n = 0: (n + 1) / c_base = 1e308 is finite, so log1p applies
  // ln(1 + 1e308) = 308 · ln 10 = 308 · 2.302585092994046 = 709.1962086421661, so C = 1 + 709.1962086421661
  it('uses log1p while (n + 1) / c_base is still finite', () => {
    const schedule: ExplorationSchedule = { kind: 'pmcts-dynamic', cInit: 1, cBase: 1e-308 };
    expect(explorationCoefficient(schedule, 0)).toBeCloseTo(710.1962086421661, 10);
  });

  // n = 1: (n + 1) / c_base = 2e308 exceeds Number.MAX_VALUE ≈ 1.797e308 and overflows, although its logarithm is finite
  // ln(1 + 2e308) = ln 2 + 308 · ln 10 = 0.6931471805599453 + 709.1962086421661 = 709.8893558227260
  // Across the overflow boundary C(1) − C(0) must be ln(2e308 / 1e308) = ln 2, with no jump
  it('stays finite and continuous when (n + 1) / c_base overflows', () => {
    const schedule: ExplorationSchedule = { kind: 'pmcts-dynamic', cInit: 1, cBase: 1e-308 };
    const below = explorationCoefficient(schedule, 0);
    const above = explorationCoefficient(schedule, 1);
    expect(Number.isFinite(above)).toBe(true);
    expect(above).toBeCloseTo(710.889355822726, 10);
    expect(above - below).toBeCloseTo(0.6931471805599453, 10);
  });

  // c_base = Number.MIN_VALUE = 2^-1074, the smallest positive float64, so 1 / c_base = 2^1074 overflows
  // n = 0: C = 1.25 + ln 1 − ln 2^-1074 = 1.25 + 1074 · 0.6931471805599453 = 1.25 + 744.4400719213812
  // n = 2^53 − 1: C ≈ 1.25 + 53 · ln 2 + 1074 · ln 2 = 1.25 + 1127 · 0.6931471805599453 = 1.25 + 781.1768724910583
  it('stays finite for the smallest positive c_base and the largest visit count', () => {
    const schedule: ExplorationSchedule = { kind: 'pmcts-dynamic', cInit: 1.25, cBase: Number.MIN_VALUE };
    expect(explorationCoefficient(schedule, 0)).toBeCloseTo(745.6900719213812, 10);
    expect(explorationCoefficient(schedule, Number.MAX_SAFE_INTEGER)).toBeCloseTo(782.4268724910584, 10);
  });

  // Adding at most about 781 to Number.MAX_VALUE rounds back to Number.MAX_VALUE, because its ulp is 2^971
  it('returns a finite coefficient when c_init is the largest finite float64', () => {
    const tiny: ExplorationSchedule = { kind: 'pmcts-dynamic', cInit: Number.MAX_VALUE, cBase: Number.MIN_VALUE };
    expect(explorationCoefficient(tiny, Number.MAX_SAFE_INTEGER)).toBe(Number.MAX_VALUE);
    expect(explorationCoefficient({ kind: 'constant', cPuct: Number.MAX_VALUE }, 0)).toBe(Number.MAX_VALUE);
  });
});

describe('invalid exploration inputs', () => {
  const schedules: readonly [string, unknown, SearchErrorCode][] = [
    ['zero c_puct', { kind: 'constant', cPuct: 0 }, 'invalid-exploration'],
    ['negative c_puct', { kind: 'constant', cPuct: -1 }, 'invalid-exploration'],
    ['NaN c_puct', { kind: 'constant', cPuct: Number.NaN }, 'invalid-number'],
    ['infinite c_puct', { kind: 'constant', cPuct: Number.POSITIVE_INFINITY }, 'invalid-number'],
    ['missing c_puct', { kind: 'constant' }, 'invalid-number'],
    ['zero c_base', { kind: 'pmcts-dynamic', cInit: 1.25, cBase: 0 }, 'invalid-exploration'],
    ['negative c_init', { kind: 'pmcts-dynamic', cInit: -1.25, cBase: 19652 }, 'invalid-exploration'],
    ['unknown kind', { kind: 'ucb1', c: 1 }, 'invalid-exploration'],
    ['null schedule', null, 'invalid-exploration'],
  ];
  for (const [why, schedule, code] of schedules) {
    it(`rejects ${why}`, () => {
      expectSearchError(() => explorationCoefficient(schedule as ExplorationSchedule, 1), code);
    });
  }

  it('rejects invalid parent counts', () => {
    const schedule: ExplorationSchedule = { kind: 'constant', cPuct: 1 };
    expectSearchError(() => explorationCoefficient(schedule, -1), 'invalid-visit-count');
    expectSearchError(() => explorationCoefficient(schedule, 2.5), 'invalid-visit-count');
    expectSearchError(() => explorationCoefficient(schedule, Number.NaN), 'invalid-number');
  });
});
