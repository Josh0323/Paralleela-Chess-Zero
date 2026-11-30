import { SearchError, assertFiniteNumber } from './errors.js';

// A float32 softmax can miss a sum of 1 by about 1e-7; 1e-6 accepts that and still rejects unrenormalized masking
export const PRIOR_SUM_TOLERANCE = 1e-6;

// Bad priors are rejected, never rescaled, so an evaluator or masking bug cannot hide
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
      `Priors must sum to 1 within ${PRIOR_SUM_TOLERANCE}, but they sum to ${sum}`,
    );
  }
}

export function assertPrior(value: unknown, what: string): asserts value is number {
  assertFiniteNumber(value, what);
  if (value < 0 || value > 1) {
    throw new SearchError('invalid-prior', `${what} must lie in [0, 1], received ${value}`);
  }
}
