/**
 * PB-DD-1, PB-ESS-1, PB-RED-1, PB-W-1 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §9): deduplication and Eqs. 8–9 on hand-computed data
 */

import { describe, expect, it } from 'vitest';

import { deduplicate, nodeBackups, updatedStatistics } from '../../src/pmcts/index.js';

describe('PB-DD-1 deduplication (Alg. 2 step 11)', () => {
  it('merges duplicates into the smallest index with log Σ w, and keeps unique particles unchanged', () => {
    const out = deduplicate([
      { particle: 0, finalSlot: 5, logWeight: 0.2 },
      { particle: 1, finalSlot: 3, logWeight: 0.5 },
      { particle: 2, finalSlot: 5, logWeight: -0.1 },
      { particle: 3, finalSlot: 5, logWeight: Math.log(0.25) },
    ]);
    expect(out.map((p) => [p.particle, p.finalSlot, p.members])).toEqual([
      [0, 5, [0, 2, 3]],
      [1, 3, [1]],
    ]);
    expect(Math.exp(out[0]!.logWeight)).toBeCloseTo(Math.exp(0.2) + Math.exp(-0.1) + 0.25, 14);
    expect(out[1]!.logWeight).toBe(0.5);
  });

  it('preserves the total weight', () => {
    const ps = [0, 1, 2, 3, 4, 5].map((n) => ({ particle: n, finalSlot: n % 3, logWeight: n * 0.37 - 1 }));
    const total = ps.reduce((s, p) => s + Math.exp(p.logWeight), 0);
    expect(deduplicate(ps).reduce((s, p) => s + Math.exp(p.logWeight), 0)).toBeCloseTo(total, 12);
  });
});

describe('PB-ESS-1 normalization, ν and ESS (Eq. 8, p. 6) and the Eq. 9 update', () => {
  it('unequal weights: hand-computed ν, ESS and update', () => {
    // A: w = 2 through nodes 0, 1 with returns 0.5, −0.5; B: w = 1 through nodes 0, 2 with returns −0.25, 0.25
    const b = nodeBackups([
      { logWeight: Math.log(2), nodes: [0, 1], returns: [0.5, -0.5] },
      { logWeight: 0, nodes: [0, 2], returns: [-0.25, 0.25] },
    ]);
    expect(b.map((x) => [x.node, x.count])).toEqual([
      [0, 2],
      [1, 1],
      [2, 1],
    ]);
    // Node 0: w̄ = 2/3, 1/3; ν = 2/3·0.5 + 1/3·(−0.25) = 0.25; ESS = 1/(4/9 + 1/9) = 9/5
    expect(b[0]!.nu).toBeCloseTo(0.25, 15);
    expect(b[0]!.ess).toBeCloseTo(1.8, 14);
    expect(b[1]).toMatchObject({ nu: -0.5, ess: 1 });
    expect(b[2]).toMatchObject({ nu: 0.25, ess: 1 });
    // v = 0.1, M = 3: v' = 0.1 + 0.15·1.8/4.8 = 0.15625, M' = 4.8
    const u = updatedStatistics(0.1, 3, b[0]!);
    expect(u.v).toBeCloseTo(0.15625, 14);
    expect(u.M).toBeCloseTo(4.8, 14);
  });

  it('weights only matter relative to each other at each node', () => {
    const a = nodeBackups([
      { logWeight: 100, nodes: [0], returns: [1] },
      { logWeight: 101, nodes: [0], returns: [0] },
    ])[0]!;
    const w1 = 1 / (1 + Math.E);
    expect(a.nu).toBeCloseTo(w1, 14);
    expect(a.ess).toBeCloseTo(1 / (w1 * w1 + (1 - w1) ** 2), 12);
  });
});

describe('PB-RED-1 equal weights and no duplicates reduce to Simple PMCTS (Alg. 1, Eq. 6)', () => {
  it('ESS = k and ν = the mean, so Eq. 9 equals Eq. 6', () => {
    const returns = [0.5, -0.25, 0.75, 0.125];
    const b = nodeBackups(returns.map((r) => ({ logWeight: -0.7, nodes: [0], returns: [r] })))[0]!;
    expect(b.ess).toBeCloseTo(4, 14);
    const mean = returns.reduce((s, r) => s + r, 0) / 4;
    expect(b.nu).toBeCloseTo(mean, 15);
    const u = updatedStatistics(0.2, 5, b);
    expect(u.v).toBeCloseTo(0.2 + ((mean - 0.2) * 4) / 9, 14);
    expect(u.M).toBeCloseTo(9, 14);
  });
});

describe('PB-W-1 one particle (Theorem 2)', () => {
  it('N = 1: the normalized weight is 1 and ESS = 1 whatever the log-weight', () => {
    for (const lw of [-50, 0, 3.7, 600]) {
      const b = nodeBackups([{ logWeight: lw, nodes: [0, 4], returns: [0.3, -0.3] }]);
      expect(b.map((x) => [x.ess, x.nu, x.normalizedSum])).toEqual([
        [1, 0.3, 1],
        [1, -0.3, 1],
      ]);
    }
  });
});
