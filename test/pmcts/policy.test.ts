/**
 * PB-POL-1/2/3 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §9, B2): completed Q, v_mix, rescale, β, I_reg and the ideal proposal
 * Expected values are written with plain exp/normalize arithmetic, not the log-domain code under test
 */

import { describe, expect, it } from 'vitest';

import { PmctsError, mixedValue, nodePolicy } from '../../src/pmcts/index.js';

function normalize(xs: readonly number[]): number[] {
  const s = xs.reduce((a, b) => a + b, 0);
  return xs.map((x) => x / s);
}

describe('PB-POL-1 completed Q and v_mix (Eqs. 45–47)', () => {
  const priors = [0.5, 0.3, 0.2];
  const children = [{ q: 0.4, visits: 2 }, null, { q: -0.2, visits: 1 }];

  it('v_mix = (v_φ + ΣM · Σ_visited π q / Σ_visited π)/(1 + ΣM)', () => {
    // (0.1 + 3 · (0.5·0.4 + 0.2·(−0.2))/0.7)/4 = (0.1 + 3 · 0.16/0.7)/4
    expect(mixedValue(priors, 0.1, children)).toBeCloseTo((0.1 + (3 * 0.16) / 0.7) / 4, 15);
    expect(mixedValue(priors, 0.1, children)).toBeCloseTo(0.19642857142857142, 15);
  });

  it('with no visited child, v_mix = v_φ', () => {
    expect(mixedValue(priors, -0.375, [null, null, null])).toBe(-0.375);
  });

  it('completes unvisited actions with v_mix and keeps visited q', () => {
    const p = nodePolicy({ priors, rawValue: 0.1, children, eta: 1.5 });
    expect(p.completedQ[0]).toBe(0.4);
    expect(p.completedQ[1]).toBe(p.vMix);
    expect(p.completedQ[2]).toBe(-0.2);
  });

  it('rejects a visited child with zero prior (§12.1)', () => {
    expect(() => mixedValue([1, 0], 0, [null, { q: 0, visits: 1 }])).toThrow(PmctsError);
  });
});

describe('PB-POL-2 rescale and β (MCTX qtransforms.py:141-152; Table 1)', () => {
  it('rescales completed Q to [0, 1] and uses β = (50 + max M)·0.1', () => {
    const p = nodePolicy({ priors: [0.5, 0.3, 0.2], rawValue: 0.1, children: [{ q: 0.4, visits: 2 }, null, { q: -0.2, visits: 1 }], eta: 1.5 });
    expect(p.rescaledQ[0]).toBe(1);
    expect(p.rescaledQ[2]).toBe(0);
    expect(p.rescaledQ[1]).toBeCloseTo((p.vMix + 0.2) / 0.6, 15);
    expect(p.beta).toBeCloseTo(5.2, 15);
  });

  it('fractional M enters β exactly', () => {
    const p = nodePolicy({ priors: [0.5, 0.5], rawValue: 0, children: [{ q: 0, visits: 3.75 }, null], eta: 1.5 });
    expect(p.beta).toBeCloseTo((50 + 3.75) * 0.1, 15);
  });

  it('equal completed Q (range below ε) rescales to 0, so the target is the prior', () => {
    const p = nodePolicy({ priors: [0.25, 0.75], rawValue: 0.3, children: [null, null], eta: 1.5 });
    expect(p.rescaledQ).toEqual([0, 0]);
    expect(Math.exp(p.logTarget[0]!)).toBeCloseTo(0.25, 15);
    expect(Math.exp(p.logTarget[1]!)).toBeCloseTo(0.75, 15);
  });
});

describe('PB-POL-3 target π = I_reg(π_θ, q) (Eq. 2) and ideal proposal π̂ ∝ π^(1/η) (Eq. 7)', () => {
  const priors = [0.5, 0.3, 0.2];
  const children = [{ q: 0.4, visits: 2 }, null, { q: -0.2, visits: 1 }];
  const p = nodePolicy({ priors, rawValue: 0.1, children, eta: 1.5 });

  it('matches π_θ·exp(β q̃) normalized', () => {
    const expected = normalize(priors.map((pr, a) => pr * Math.exp(5.2 * p.rescaledQ[a]!)));
    p.logTarget.forEach((l, a) => expect(Math.exp(l)).toBeCloseTo(expected[a]!, 14));
  });

  it('matches π^(1/η) normalized', () => {
    const target = p.logTarget.map((l) => Math.exp(l));
    const expected = normalize(target.map((x) => x ** (1 / 1.5)));
    p.logProposal.forEach((l, a) => expect(Math.exp(l)).toBeCloseTo(expected[a]!, 14));
  });

  it('η = 1 gives π̂ = π exactly', () => {
    const q = nodePolicy({ priors, rawValue: 0.1, children, eta: 1 });
    expect(q.logProposal).toEqual(q.logTarget);
  });

  it('zero priors give −Infinity in both target and proposal, and nowhere else', () => {
    const q = nodePolicy({ priors: [0, 0.6, 0, 0.4], rawValue: 0, children: [null, null, null, null], eta: 1.5 });
    expect(q.logTarget.map(Number.isFinite)).toEqual([false, true, false, true]);
    expect(q.logProposal.map(Number.isFinite)).toEqual([false, true, false, true]);
  });

  it('rejects η ≤ 0', () => {
    expect(() => nodePolicy({ priors, rawValue: 0, children, eta: 0 })).toThrow(PmctsError);
  });
});
