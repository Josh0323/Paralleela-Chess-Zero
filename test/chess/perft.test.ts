/**
 * Perft validation against published third-party counts
 *
 * Invariant checked: legal-move generation plus successor construction matches independent engines exactly
 * A single wrong count would indicate an illegal move generated, a legal move missed, or a corrupted successor
 * Category tallies localize failures, for example a castles mismatch points at castling rights handling
 * Expected values come from test/fixtures/perft-positions.ts, which cites the Chess Programming Wiki
 * None of the expected values were produced by this implementation or by chess.js
 */

import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/index.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';
import { perftNodes, perftTally } from '../helpers/perft.js';

// Deeper node-only counts replay many histories, so they get a generous timeout on slow machines
const SLOW_TIMEOUT_MS = 120_000;

describe('perft against Chess Programming Wiki reference counts', () => {
  for (const position of PERFT_POSITIONS) {
    describe(`${position.name}: ${position.exercises}`, () => {
      for (const [depth, expected] of Object.entries(position.tallies)) {
        it(`depth ${depth} full tally matches CPW (${expected.nodes} nodes)`, { timeout: SLOW_TIMEOUT_MS }, () => {
          expect(perftTally(ChessState.fromFen(position.fen), Number(depth))).toEqual(expected);
        });
      }
      for (const [depth, expected] of Object.entries(position.nodes)) {
        it(`depth ${depth} node count matches CPW (${expected} nodes)`, { timeout: SLOW_TIMEOUT_MS }, () => {
          expect(perftNodes(ChessState.fromFen(position.fen), Number(depth))).toBe(expected);
        });
      }
    });
  }
});
