import { expect } from 'vitest';

import { ChessAdapterError, ChessState, type ChessAdapterErrorCode } from '../../src/index.js';

/**
 * Asserts that a call throws a ChessAdapterError with a specific code
 *
 * Checking the code rather than the message keeps tests stable when wording changes
 * It also verifies that bad input is not reported as an internal invariant violation
 */
export function expectAdapterError(action: () => unknown, code: ChessAdapterErrorCode): void {
  let thrown: unknown;
  try {
    action();
  } catch (error) {
    thrown = error;
  }
  expect(thrown).toBeInstanceOf(ChessAdapterError);
  expect((thrown as ChessAdapterError).code).toBe(code);
}

/** Plays a sequence of UCI moves through the public API, one immutable successor at a time */
export function playAll(state: ChessState, moves: readonly string[]): ChessState {
  return moves.reduce((current, move) => current.play(move), state);
}
