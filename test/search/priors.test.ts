/**
 * Prior-distribution validation and explicit normalization
 *
 * Expected probabilities below are dyadic rationals, so each one is exactly representable and compared with toBe
 * The tolerance tests place sums on both sides of the documented 1e-6 boundary with a margin far above float64 rounding
 */

import { describe, expect, it } from 'vitest';

import { PRIOR_SUM_TOLERANCE, normalizePriors, validatePriorDistribution, type SearchErrorCode } from '../../src/index.js';
import { deepFreeze, expectSearchError } from '../helpers/search.js';

describe('validatePriorDistribution', () => {
  it('accepts exact distributions, including a single certain action and zero-prior actions', () => {
    expect(() => validatePriorDistribution([1])).not.toThrow();
    expect(() => validatePriorDistribution([0.25, 0.75])).not.toThrow();
    expect(() => validatePriorDistribution([0, 0.5, 0, 0.5])).not.toThrow();
  });

  it('pins the tolerance at 1e-6', () => {
    expect(PRIOR_SUM_TOLERANCE).toBe(1e-6);
  });

  // 0.5 + (0.5 + 9e-7) = 1 + 9e-7, which is within 1e-6, and the rounding error near 1 is about 1.1e-16
  it('accepts a sum just inside the tolerance above 1', () => {
    expect(() => validatePriorDistribution([0.5, 0.5 + 9e-7])).not.toThrow();
  });

  it('accepts a sum just inside the tolerance below 1', () => {
    expect(() => validatePriorDistribution([0.5, 0.5 - 9e-7])).not.toThrow();
  });

  // 1 + 1.1e-6 exceeds the tolerance by 1e-7, which is nine orders of magnitude above float64 rounding at 1
  it('rejects a sum just outside the tolerance above 1', () => {
    expectSearchError(() => validatePriorDistribution([0.5, 0.5 + 1.1e-6]), 'invalid-distribution');
  });

  it('rejects a sum just outside the tolerance below 1', () => {
    expectSearchError(() => validatePriorDistribution([0.5, 0.5 - 1.1e-6]), 'invalid-distribution');
  });

  // A masked but not renormalized vector is the realistic failure, and validation must not quietly rescale it
  it('rejects an unnormalized masked vector instead of rescaling it', () => {
    const masked = deepFreeze([0.2, 0, 0.3]);
    expectSearchError(() => validatePriorDistribution(masked), 'invalid-distribution');
    expect(masked).toEqual([0.2, 0, 0.3]);
  });

  const invalid: readonly [string, unknown, SearchErrorCode][] = [
    ['empty vector', [], 'empty-action-set'],
    ['NaN entry', [Number.NaN, 1], 'invalid-number'],
    ['infinite entry', [Number.POSITIVE_INFINITY], 'invalid-number'],
    ['string entry', ['0.5', 0.5], 'invalid-number'],
    ['negative prior that still sums to 1', [-0.5, 1.5], 'invalid-prior'],
    ['prior above 1', [1.5], 'invalid-prior'],
    ['all zero', [0, 0], 'invalid-distribution'],
  ];
  for (const [why, priors, code] of invalid) {
    it(`rejects ${why}`, () => {
      expectSearchError(() => validatePriorDistribution(priors as number[]), code);
    });
  }
});

describe('normalizePriors', () => {
  // [1, 3] has sum 4, so the result is [1/4, 3/4]
  // Normalizing by the maximum instead would give [1/3, 1], and skipping normalization would return the input
  it('divides each weight by the sum', () => {
    expect(normalizePriors([1, 3])).toEqual([0.25, 0.75]);
  });

  // [2, 1, 0, 1] has sum 4, so the result is [1/2, 1/4, 0, 1/4] and the masked zero stays exactly zero
  it('keeps masked zeros at zero and preserves order', () => {
    expect(normalizePriors([2, 1, 0, 1])).toEqual([0.5, 0.25, 0, 0.25]);
  });

  it('maps a single positive weight to probability 1', () => {
    expect(normalizePriors([0.3])).toEqual([1]);
  });

  it('produces a vector that passes validation', () => {
    expect(() => validatePriorDistribution(normalizePriors([0.1, 0.2, 0.3]))).not.toThrow();
  });

  it('returns a new frozen array and leaves the input untouched', () => {
    const weights = deepFreeze([2, 2]);
    const result = normalizePriors(weights);
    expect(result).not.toBe(weights);
    expect(Object.isFrozen(result)).toBe(true);
    expect(weights).toEqual([2, 2]);
  });

  // AZG falls back to a uniform distribution here, and this project rejects instead so an all-masked policy is never hidden
  it('rejects an all-zero vector rather than substituting a uniform distribution', () => {
    expectSearchError(() => normalizePriors([0, 0, 0]), 'invalid-distribution');
  });

  it('rejects empty, negative, NaN, infinite, and overflowing inputs', () => {
    expectSearchError(() => normalizePriors([]), 'empty-action-set');
    expectSearchError(() => normalizePriors([1, -1, 1]), 'invalid-prior');
    expectSearchError(() => normalizePriors([Number.NaN]), 'invalid-number');
    expectSearchError(() => normalizePriors([Number.POSITIVE_INFINITY]), 'invalid-number');
    expectSearchError(() => normalizePriors([Number.MAX_VALUE, Number.MAX_VALUE]), 'invalid-distribution');
  });
});
