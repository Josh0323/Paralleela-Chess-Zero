/**
 * Validation and explicit normalization of prior distributions P(s, ·) over the legal actions of one state
 *
 * AZ17 Methods › Representation masks illegal moves "by setting their probabilities to zero, and re-normalising the probabilities for remaining moves"
 * That re-normalization is exposed here as normalizePriors and is never applied implicitly by validation or selection
 * A distribution that fails validation is rejected, because silently rescaling it would hide an evaluator or masking bug
 */

import { SearchError, assertFiniteNumber } from './errors.js';

/**
 * Largest accepted |Σ_a P(s,a) − 1| for a prior vector, inclusive
 *
 * This is a project choice and is not taken from any cited paper
 * Priors copied from a float32 softmax carry relative rounding of about 6e-8 per entry, so their float64 sum can miss 1 by roughly 1e-7
 * Priors renormalized in float64 by normalizePriors miss 1 only by about 1e-16
 * A tolerance of 1e-6 accepts both while rejecting any vector whose unrenormalized masked mass is at least 1e-6
 */
export const PRIOR_SUM_TOLERANCE = 1e-6;

/**
 * Checks that priors form a probability distribution over a nonempty action set
 *
 * Each entry must be finite and in [0, 1], and the left-to-right float64 sum must be within PRIOR_SUM_TOLERANCE of 1
 * The input is not modified and is not rescaled
 *
 * @param priors - P(s,a) for each legal action, in any fixed order
 * @throws SearchError with code 'empty-action-set', 'invalid-number', 'invalid-prior', or 'invalid-distribution'
 */
export function validatePriorDistribution(priors: readonly number[]): void {
  if (!Array.isArray(priors) || priors.length === 0) {
    throw new SearchError('empty-action-set', 'A prior distribution needs at least one action');
  }
  let sum = 0;
  for (let i = 0; i < priors.length; i++) {
    const p = priors[i];
    assertPrior(p, `Prior at index ${i}`);
    sum += p;
  }
  if (!(Math.abs(sum - 1) <= PRIOR_SUM_TOLERANCE)) {
    throw new SearchError(
      'invalid-distribution',
      `Priors must sum to 1 within ${PRIOR_SUM_TOLERANCE}, but they sum to ${sum}; use normalizePriors explicitly if rescaling is intended`,
    );
  }
}

/**
 * Rescales nonnegative weights to a probability distribution by dividing each weight by their sum
 *
 * This is the explicit form of AZ17's mask-and-renormalize step, to be applied by the caller after illegal moves are removed
 * The sum is accumulated left to right, so the result is deterministic for a fixed input order
 * An all-zero vector is rejected rather than replaced by a uniform distribution
 * AZG MCTS.py lines 91–98 instead fall back to uniform with a logged error, which this project deliberately does not reproduce
 *
 * @param weights - Nonnegative finite weights, one per legal action
 * @returns A new frozen array of probabilities in the same order
 * @throws SearchError with code 'empty-action-set', 'invalid-number', 'invalid-prior', or 'invalid-distribution'
 */
export function normalizePriors(weights: readonly number[]): readonly number[] {
  if (!Array.isArray(weights) || weights.length === 0) {
    throw new SearchError('empty-action-set', 'Cannot normalize an empty weight vector');
  }
  let sum = 0;
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i];
    assertFiniteNumber(w, `Weight at index ${i}`);
    if (w < 0) {
      throw new SearchError('invalid-prior', `Weight at index ${i} is negative: ${w}`);
    }
    sum += w;
  }
  if (!(sum > 0)) {
    throw new SearchError('invalid-distribution', 'Cannot normalize weights whose sum is zero');
  }
  // An overflowing sum would turn every probability into zero
  if (!Number.isFinite(sum)) {
    throw new SearchError('invalid-distribution', 'Weight sum overflows float64');
  }
  return Object.freeze(weights.map((w) => w / sum));
}

/**
 * Asserts that a single prior probability is a finite number in [0, 1]
 *
 * @throws SearchError with code 'invalid-number' or 'invalid-prior'
 */
export function assertPrior(value: unknown, what: string): asserts value is number {
  assertFiniteNumber(value, what);
  if (value < 0 || value > 1) {
    throw new SearchError('invalid-prior', `${what} must lie in [0, 1], received ${value}`);
  }
}
