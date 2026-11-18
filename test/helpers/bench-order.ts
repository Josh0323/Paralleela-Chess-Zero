/**
 * Reproducible rotation of the benchmark's measurement order (docs/MILESTONE2_GPU_SELECTION_SPEC.md §15.1)
 *
 * Each repetition runs every method once, in an order drawn by a seeded Fisher–Yates shuffle,
 * so slow drift (clocks, temperature, power) is spread over all methods instead of always penalising the one measured last
 */

import { createRng } from '../../src/index.js';

/** One permutation of methods per repetition; the same seed always gives the same orders */
export function measurementOrders<T extends string>(seed: number, repetitions: number, methods: readonly T[]): T[][] {
  const rng = createRng(seed);
  const out: T[][] = [];
  for (let r = 0; r < repetitions; r++) {
    const order = [...methods];
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j]!, order[i]!];
    }
    out.push(order);
  }
  return out;
}
