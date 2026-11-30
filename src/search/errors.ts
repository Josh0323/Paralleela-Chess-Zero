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

export class SearchError extends Error {
  readonly code: SearchErrorCode;

  constructor(code: SearchErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'SearchError';
    this.code = code;
  }
}

// NaN compares false with everything, so an unchecked NaN would silently lose every argmax
export function assertFiniteNumber(value: unknown, what: string): asserts value is number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new SearchError('invalid-number', `${what} must be a finite number, received ${String(value)}`);
  }
}

export function assertUnitValue(value: unknown, what: string): asserts value is number {
  assertFiniteNumber(value, what);
  if (value < -1 || value > 1) {
    throw new SearchError('invalid-value', `${what} must lie in [-1, 1], received ${value}`);
  }
}
