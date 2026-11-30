import { describe, expect, it } from 'vitest';

import { createRng } from '../../src/index.js';

describe('createRng', () => {
  it('is deterministic per seed and returns 24-bit floats in [0, 1)', () => {
    const a = createRng(7);
    const b = createRng(7);
    for (let i = 0; i < 1000; i++) {
      const x = a();
      expect(x).toBe(b());
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
      expect(Number.isInteger(x * 2 ** 24)).toBe(true);
    }
  });

  it('gives different streams for different seeds', () => {
    expect(createRng(1)()).not.toBe(createRng(2)());
  });
});
