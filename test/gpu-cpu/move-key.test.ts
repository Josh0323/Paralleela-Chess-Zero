/**
 * SER-1 and SER-1b (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3.4, §9.1): the move key preserves canonical MoveId order exactly
 *
 * Sorting all 20480 structural strings with compareMoveIds and finding strictly increasing keys proves the order isomorphism,
 * because both are strict total orders on the same finite set
 */

import { describe, expect, it } from 'vitest';

import { ChessState, compareMoveIds, createRng, parseMoveId, type MoveId } from '../../src/index.js';
import { MOVE_KEY_COUNT, decodeMoveKey, encodeMoveKey, structuralKey, structuralString } from '../../src/gpu/move-key.js';
import { allStructuralStrings, expectGpuError, randomPositions } from '../helpers/gpu.js';

const ALL = allStructuralStrings();

function isCanonical(text: string): boolean {
  try {
    parseMoveId(text);
    return true;
  } catch {
    return false;
  }
}

describe('SER-1: structural keys are an order isomorphism onto [0, 20480)', () => {
  it('covers exactly 20480 strings and keys, each key used once', () => {
    expect(ALL).toHaveLength(MOVE_KEY_COUNT);
    expect(new Set(ALL.map(structuralKey)).size).toBe(MOVE_KEY_COUNT);
    for (const text of ALL) {
      const key = structuralKey(text);
      expect(Number.isInteger(key) && key >= 0 && key < MOVE_KEY_COUNT).toBe(true);
      expect(structuralString(key)).toBe(text);
    }
  });

  it('gives strictly increasing keys along the compareMoveIds order of all strings', () => {
    const sorted = [...ALL].sort((a, b) => compareMoveIds(a as MoveId, b as MoveId));
    for (let i = 1; i < sorted.length; i++) {
      expect(structuralKey(sorted[i - 1]), `${sorted[i - 1]} < ${sorted[i]}`).toBeLessThan(structuralKey(sorted[i]));
    }
    // The isomorphism maps the minimum and maximum strings to the end keys
    expect(structuralKey(sorted[0])).toBe(0);
    expect(structuralKey(sorted[sorted.length - 1])).toBe(MOVE_KEY_COUNT - 1);
  });

  it('agrees with compareMoveIds in sign on one million seeded random pairs', () => {
    const rng = createRng(20261112);
    for (let i = 0; i < 1_000_000; i++) {
      const a = ALL[Math.floor(rng() * ALL.length)]!;
      const b = ALL[Math.floor(rng() * ALL.length)]!;
      const expected = Math.sign(compareMoveIds(a as MoveId, b as MoveId));
      const actual = Math.sign(structuralKey(a) - structuralKey(b));
      if (actual !== expected) expect(`${a} vs ${b}: ${actual}`).toBe(`${a} vs ${b}: ${expected}`);
    }
  });
});

describe('SER-1: encodeMoveKey accepts exactly the canonical MoveIds', () => {
  it('encodes every identifier parseMoveId accepts and rejects every other structural string', () => {
    let canonical = 0;
    for (const text of ALL) {
      if (isCanonical(text)) {
        canonical++;
        expect(encodeMoveKey(text)).toBe(structuralKey(text));
        expect(decodeMoveKey(structuralKey(text))).toBe(text);
      } else {
        expectGpuError(() => encodeMoveKey(text), 'move-order');
        expectGpuError(() => decodeMoveKey(structuralKey(text)), 'move-order');
      }
    }
    // 64 · 63 non-promotion moves, plus 4 promotions to each of the 16 last-rank squares from the 63 other squares
    expect(canonical).toBe(64 * 63 + 16 * 63 * 4);
  });

  it('encodes every legal move of many real positions, preserving their compareMoveIds order', () => {
    for (const state of randomPositions(7, 30, 60)) {
      const legal = [...state.legalMoveIds()].sort(compareMoveIds);
      const keys = legal.map(encodeMoveKey);
      for (let i = 1; i < keys.length; i++) expect(keys[i - 1]).toBeLessThan(keys[i]!);
    }
    const promotions = ChessState.fromFen('8/P6k/8/8/8/8/8/K7 w - - 0 1').legalMoveIds().filter((m) => m.length === 5);
    expect(promotions.map(encodeMoveKey)).toEqual(promotions.map(structuralKey));
    expect(promotions).toHaveLength(4);
  }, 60_000);
});

describe('SER-1b: malformed identifiers and keys are rejected', () => {
  it.each([
    'E2E4', 'e2e4Q', 'e7e8k', 'e2e', 'e2e4qq', 'e0e4', 'e9e4', 'i2i4', '', ' e2e4', 'e2e4 ', 'e2-e4', '0000',
    42, null, undefined, {}, ['e2e4'],
  ])('rejects %j', (value) => {
    expectGpuError(() => encodeMoveKey(value as string), 'move-order');
  });

  it.each(['e2e2', 'a7a6q', 'e2e4q', 'h1h1n'])('rejects the structurally valid but non-canonical %s', (text) => {
    expectGpuError(() => encodeMoveKey(text), 'move-order');
  });

  it.each([-1, MOVE_KEY_COUNT, 1.5, Number.NaN, Infinity])('rejects key %s', (key) => {
    expectGpuError(() => decodeMoveKey(key), 'move-order');
    expectGpuError(() => structuralString(key), 'move-order');
  });
});
