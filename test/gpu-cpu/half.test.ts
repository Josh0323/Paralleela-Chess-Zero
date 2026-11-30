/**
 * float32 → binary16 conversion (src/gpu/lc0/half.ts): exact cases, rounding to nearest even, overflow, subnormals, and the
 * portable path agreeing with the runtime's Float16Array where there is one
 */

import { describe, expect, it } from 'vitest';

import { toHalf, toHalfBits } from '../../src/gpu/lc0/half.js';

describe('toHalfBits', () => {
  it.each([
    [0, 0x0000],
    [-0, 0x8000],
    [1, 0x3c00],
    [-2, 0xc000],
    [0.5, 0x3800],
    [65504, 0x7bff],
    [Infinity, 0x7c00],
    [-Infinity, 0xfc00],
    [2 ** -14, 0x0400], // smallest normal
    [2 ** -24, 0x0001], // smallest subnormal
    [2 ** -25, 0x0000], // halfway to the smallest subnormal: ties to even, so zero
    [3 * 2 ** -25, 0x0002], // halfway between subnormals 1 and 2: ties to even, so 2
    [1 + 2 ** -11, 0x3c00], // halfway between 1 and the next half: ties to even
    [1 + 3 * 2 ** -11, 0x3c02],
    [65520, 0x7c00], // rounds up past the largest half
    [65519, 0x7bff],
  ])('converts %d to 0x%s', (x, bits) => {
    expect(toHalfBits(x).toString(16)).toBe(bits.toString(16));
  });

  it('maps NaN to a NaN', () => {
    const bits = toHalfBits(NaN);
    expect(bits & 0x7c00).toBe(0x7c00);
    expect(bits & 0x3ff).not.toBe(0);
  });

  const Native = (globalThis as { Float16Array?: new (values: ArrayLike<number>) => ArrayLike<number> & { buffer: ArrayBuffer } }).Float16Array;
  it.skipIf(Native === undefined)('agrees with the runtime Float16Array on random and edge values', () => {
    let s = 1;
    const next = (): number => (s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32;
    const values = Float32Array.from({ length: 20_000 }, (_, i) => (next() - 0.5) * 2 ** ((i % 60) - 30));
    const native = new Uint16Array(new Native!(values).buffer);
    for (let i = 0; i < values.length; i++) expect(toHalfBits(values[i]!), `${values[i]}`).toBe(native[i]);
    expect(Array.from(toHalf(values))).toEqual(Array.from(native));
  });
});
