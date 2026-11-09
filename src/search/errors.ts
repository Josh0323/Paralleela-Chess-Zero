/**
 * Error codes let callers distinguish malformed search inputs without parsing messages
 *
 * 'invalid-number' means a value is NaN, infinite, or not a number at all
 * 'invalid-visit-count' means a visit count is negative, fractional, or beyond the exact integer range
 * 'invalid-prior' means an individual prior is outside [0, 1]
 * 'invalid-distribution' means a prior vector does not sum to 1 within PRIOR_SUM_TOLERANCE, or cannot be normalized
 * 'invalid-value' means a backed-up or initial value lies outside [-1, 1]
 * 'inconsistent-statistics' means N(s,a) and W(s,a) cannot both be true of the same edge
 * 'empty-action-set' means selection or normalization received no actions
 * 'duplicate-action' means two edges of one state share a move identifier
 * 'invalid-exploration' means an exploration coefficient or schedule parameter is invalid
 * 'ambiguous-perspective' means a value or path does not name players that alternate as chess requires
 * 'not-terminal' means a terminal value was requested for an ongoing position
 * 'empty-path' means a backup was requested for a path with no edges
 * 'non-finite-result' means valid finite inputs produced a result that float64 cannot represent, such as an overflowing exploration bonus
 */
export type SearchErrorCode =
  | 'invalid-number'
  | 'invalid-visit-count'
  | 'invalid-prior'
  | 'invalid-distribution'
  | 'invalid-value'
  | 'inconsistent-statistics'
  | 'empty-action-set'
  | 'duplicate-action'
  | 'invalid-exploration'
  | 'ambiguous-perspective'
  | 'not-terminal'
  | 'empty-path'
  | 'non-finite-result';

/** The single error type thrown by the search mathematics */
export class SearchError extends Error {
  readonly code: SearchErrorCode;

  constructor(code: SearchErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'SearchError';
    this.code = code;
  }
}

/**
 * Asserts that a value is a finite JavaScript number
 *
 * Every arithmetic input passes through here because NaN compares false with everything and would silently lose every argmax
 *
 * @throws SearchError with code 'invalid-number'
 */
export function assertFiniteNumber(value: unknown, what: string): asserts value is number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new SearchError('invalid-number', `${what} must be a finite number, received ${String(value)}`);
  }
}

/**
 * Asserts that a value is a value estimate in [-1, 1]
 *
 * AZ17 scores game outcomes as z in {-1, 0, +1} and trains v toward E[z|s], so every value and every mean of values lies in [-1, 1]
 *
 * @throws SearchError with code 'invalid-number' or 'invalid-value'
 */
export function assertUnitValue(value: unknown, what: string): asserts value is number {
  assertFiniteNumber(value, what);
  if (value < -1 || value > 1) {
    throw new SearchError('invalid-value', `${what} must lie in [-1, 1], received ${value}`);
  }
}
