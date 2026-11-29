/**
 * Edge statistics, the Q = W / N invariant, and single-edge backup
 *
 * All backed-up values here are dyadic rationals, so every intermediate W is exact and compared with toBe
 * One test deliberately uses non-dyadic values to show where a tolerance is required and why
 */

import { describe, expect, it } from 'vitest';

import {
  applyEdgeBackup,
  applyVirtualLoss,
  createEdgeStats,
  initialEdgeStats,
  meanActionValue,
  type EdgeStats,
  type SearchErrorCode,
} from '../../src/index.js';
import { deepFreeze, expectSearchError } from '../helpers/search.js';

describe('initialEdgeStats', () => {
  // AGZ preprint p. 26 initializes a new edge to N = 0, W = 0, P = p_a
  it('starts at N = 0 and W = 0 with the given prior, and is frozen', () => {
    const stats = initialEdgeStats(0.4);
    expect(stats).toEqual({ prior: 0.4, visits: 0, totalValue: 0 });
    expect(Object.isFrozen(stats)).toBe(true);
  });

  it('leaves Q undefined for an unvisited edge instead of inventing 0', () => {
    expectSearchError(() => meanActionValue(initialEdgeStats(0.4)), 'inconsistent-statistics');
  });
});

describe('visit-count updates and the mean-value invariant', () => {
  // Hand trace from P = 0.4, N = 0, W = 0
  // After +0.5: N = 1, W = 0.5, Q = 0.5 / 1 = 0.5
  // After −0.25: N = 2, W = 0.25, Q = 0.25 / 2 = 0.125
  // After +1: N = 3, W = 1.25, Q = 1.25 / 3 = 0.41666…
  it('increments N by exactly one per backup and keeps Q = W / N', () => {
    const s0 = initialEdgeStats(0.4);
    const s1 = applyEdgeBackup(s0, 0.5);
    const s2 = applyEdgeBackup(s1, -0.25);
    const s3 = applyEdgeBackup(s2, 1);
    expect([s1.visits, s2.visits, s3.visits]).toEqual([1, 2, 3]);
    expect([s1.totalValue, s2.totalValue, s3.totalValue]).toEqual([0.5, 0.25, 1.25]);
    expect(meanActionValue(s1)).toBe(0.5);
    expect(meanActionValue(s2)).toBe(0.125);
    expect(meanActionValue(s3)).toBeCloseTo(5 / 12, 15);
    expect([s1.prior, s2.prior, s3.prior]).toEqual([0.4, 0.4, 0.4]);
  });

  // 0.1 + 0.2 = 0.30000000000000004 in float64, so this is the case where exact comparison is wrong
  // Q = 0.30000000000000004 / 2 differs from 0.15 by about 2.8e-17, well inside toBeCloseTo(…, 15)
  it('requires a tolerance only for non-dyadic values', () => {
    const stats = applyEdgeBackup(applyEdgeBackup(initialEdgeStats(1), 0.1), 0.2);
    expect(stats.totalValue).not.toBe(0.3);
    expect(meanActionValue(stats)).toBeCloseTo(0.15, 15);
  });

  it('leaves the input statistics unchanged and returns a new frozen object', () => {
    const before = deepFreeze({ prior: 0.5, visits: 2, totalValue: 1 });
    const after = applyEdgeBackup(before, -1);
    expect(after).not.toBe(before);
    expect(before).toEqual({ prior: 0.5, visits: 2, totalValue: 1 });
    expect(after).toEqual({ prior: 0.5, visits: 3, totalValue: 0 });
    expect(Object.isFrozen(after)).toBe(true);
  });

  it('accepts the boundary values ±1 and the boundary |W| = N', () => {
    expect(applyEdgeBackup(initialEdgeStats(1), 1).totalValue).toBe(1);
    expect(applyEdgeBackup(initialEdgeStats(1), -1).totalValue).toBe(-1);
    expect(() => createEdgeStats({ prior: 1, visits: 4, totalValue: -4 })).not.toThrow();
  });

  it('rejects backed-up values just outside [-1, 1]', () => {
    expectSearchError(() => applyEdgeBackup(initialEdgeStats(1), 1 + Number.EPSILON), 'invalid-value');
    expectSearchError(() => applyEdgeBackup(initialEdgeStats(1), -1 - Number.EPSILON), 'invalid-value');
    expectSearchError(() => applyEdgeBackup(initialEdgeStats(1), Number.NaN), 'invalid-number');
    expectSearchError(() => applyEdgeBackup(initialEdgeStats(1), Number.POSITIVE_INFINITY), 'invalid-number');
  });
});

describe('applyVirtualLoss', () => {
  it('adds k visits worth −1 each, keeps the prior and |W| ≤ N, and returns a new frozen object', () => {
    const before = deepFreeze({ prior: 0.25, visits: 2, totalValue: 1.5 });
    const after = applyVirtualLoss(before, 3);
    expect(before).toEqual({ prior: 0.25, visits: 2, totalValue: 1.5 });
    expect(after).toEqual({ prior: 0.25, visits: 5, totalValue: -1.5 });
    expect(Object.isFrozen(after)).toBe(true);
    expect(applyVirtualLoss(initialEdgeStats(0.5), 1)).toEqual({ prior: 0.5, visits: 1, totalValue: -1 });
    expect(applyVirtualLoss(createEdgeStats({ prior: 1, visits: 4, totalValue: -4 }), 2).totalValue).toBe(-6);
  });

  it('rejects loss counts that are not nonnegative safe integers', () => {
    for (const losses of [-1, 0.5, Number.NaN, Number.MAX_SAFE_INTEGER + 1]) {
      expectSearchError(() => applyVirtualLoss(initialEdgeStats(1), losses), 'invalid-visit-count');
    }
  });
});

describe('createEdgeStats rejects malformed statistics', () => {
  const cases: readonly [string, unknown, SearchErrorCode][] = [
    ['negative visits', { prior: 0.5, visits: -1, totalValue: 0 }, 'invalid-visit-count'],
    ['fractional visits', { prior: 0.5, visits: 1.5, totalValue: 0 }, 'invalid-visit-count'],
    ['unsafe-integer visits', { prior: 0.5, visits: 2 ** 53, totalValue: 0 }, 'invalid-visit-count'],
    ['NaN visits', { prior: 0.5, visits: Number.NaN, totalValue: 0 }, 'invalid-number'],
    ['infinite W', { prior: 0.5, visits: 1, totalValue: Number.NEGATIVE_INFINITY }, 'invalid-number'],
    ['NaN prior', { prior: Number.NaN, visits: 0, totalValue: 0 }, 'invalid-number'],
    ['negative prior', { prior: -0.1, visits: 0, totalValue: 0 }, 'invalid-prior'],
    ['prior above 1', { prior: 1.1, visits: 0, totalValue: 0 }, 'invalid-prior'],
    ['nonzero W with N = 0', { prior: 0.5, visits: 0, totalValue: 0.25 }, 'inconsistent-statistics'],
    ['|W| greater than N', { prior: 0.5, visits: 2, totalValue: 2.5 }, 'inconsistent-statistics'],
    ['|W| just greater than N', { prior: 0.5, visits: 1, totalValue: -(1 + Number.EPSILON) }, 'inconsistent-statistics'],
    ['null', null, 'inconsistent-statistics'],
  ];
  for (const [why, stats, code] of cases) {
    it(`rejects ${why}`, () => {
      expectSearchError(() => createEdgeStats(stats as EdgeStats), code);
    });
  }

  it('also rejects inconsistent statistics passed directly to meanActionValue and applyEdgeBackup', () => {
    const bad = { prior: 0.5, visits: 0, totalValue: 1 } as EdgeStats;
    expectSearchError(() => meanActionValue(bad), 'inconsistent-statistics');
    expectSearchError(() => applyEdgeBackup(bad, 0), 'inconsistent-statistics');
  });
});
