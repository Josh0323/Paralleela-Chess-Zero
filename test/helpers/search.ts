import { expect } from 'vitest';

import { SearchError, toMoveId, type ActionEdge, type MoveId, type SearchErrorCode } from '../../src/index.js';

/**
 * Asserts that a call throws a SearchError with a specific code
 *
 * Checking the code distinguishes the intended rejection from an accidental TypeError or a different validation failure
 */
export function expectSearchError(action: () => unknown, code: SearchErrorCode): void {
  let thrown: unknown;
  try {
    action();
  } catch (error) {
    thrown = error;
  }
  expect(thrown).toBeInstanceOf(SearchError);
  expect((thrown as SearchError).code).toBe(code);
}

/** Builds a plain ActionEdge literal without calling any function under test */
export function edge(action: string, prior: number, visits: number, totalValue: number): ActionEdge {
  return { action: toMoveId(action), stats: { prior, visits, totalValue } };
}

/** Recursively freezes fixture data so any attempted mutation by the code under test throws in strict mode */
export function deepFreeze<T>(value: T): T {
  if (typeof value === 'object' && value !== null && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const key of Object.keys(value)) {
      deepFreeze((value as Record<string, unknown>)[key]);
    }
  }
  return value;
}

export function id(text: string): MoveId {
  return toMoveId(text);
}
