/**
 * PB-THR-1…5, PB-RNG-1/2, PB-DEPTH-1 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §5, §12.2, §12.5)
 */

import { describe, expect, it } from 'vitest';

import { createRng, hash32 } from '../../src/engine/rng.js';
import {
  PmctsError,
  THRESHOLD_RESOLUTION as R,
  assertCounterRange,
  drawCounter,
  drawU,
  quantizeProposal,
  sampleEdge,
  selectOnCpu,
} from '../../src/pmcts/index.js';
import { chainTree } from '../helpers/pmcts.js';

const logs = (ps: readonly number[]) => ps.map((p) => (p === 0 ? -Infinity : Math.log(p)));
const masses = (t: Uint32Array) => Array.from(t, (x, a) => x - (a === 0 ? 0 : t[a - 1]!));

function check(logTarget: readonly number[], logProposal: readonly number[]) {
  const q = quantizeProposal(logTarget, logProposal);
  const m = masses(q.thresholds);
  expect(q.thresholds[q.thresholds.length - 1]).toBe(R);
  expect(m.reduce((a, b) => a + b, 0)).toBe(R);
  m.forEach((mass, a) => {
    expect(mass >= 0).toBe(true);
    expect(mass > 0, `edge ${a}`).toBe(Number.isFinite(logTarget[a]!));
    expect(q.logQuantized[a]).toBe(mass === 0 ? -Infinity : Math.log(mass / R));
  });
  return { ...q, m };
}

describe('PB-THR-1 thresholds and the quantized proposal', () => {
  it('dyadic probabilities quantize exactly', () => {
    const { thresholds } = check(logs([0.25, 0.5, 0.25]), logs([0.25, 0.5, 0.25]));
    expect(Array.from(thresholds)).toEqual([R / 4, (3 * R) / 4, R]);
  });

  it('an exhaustive scan of all 2^24 draws reproduces the masses exactly', () => {
    const target = [0.11, 0.37, 0.02, 0.3, 0.2];
    const proposal = [0.13, 0.33, 0.05, 0.29, 0.2];
    const { thresholds, m } = check(logs(target), logs(proposal));
    const counts = new Array<number>(5).fill(0);
    for (let u = 0; u < R; u++) counts[sampleEdge(thresholds, 0, 5, u)]!++;
    expect(counts).toEqual(m);
  });

  it('|q̂ − π̂| ≤ K/R per edge, and q̂ is not claimed to equal π̂ (§12.2)', () => {
    const rng = createRng(7);
    for (let trial = 0; trial < 50; trial++) {
      const k = 2 + Math.floor(rng() * 60);
      const raw = Array.from({ length: k }, () => rng() + 1e-6);
      const s = raw.reduce((a, b) => a + b, 0);
      const p = raw.map((x) => x / s);
      const { m } = check(logs(p), logs(p));
      m.forEach((mass, a) => expect(Math.abs(mass / R - p[a]!)).toBeLessThanOrEqual(k / R));
    }
  });

  it('rejects inputs whose supports differ', () => {
    expect(() => quantizeProposal(logs([0.5, 0.5]), logs([1, 0]))).toThrow(PmctsError);
  });
});

describe('PB-THR-2 boundaries', () => {
  it('u = T_a − 1 selects edge a, and u = T_a the next positive edge; u = 0 and u = R − 1', () => {
    const { thresholds } = check(logs([0.25, 0.5, 0.25]), logs([0.25, 0.5, 0.25]));
    expect(sampleEdge(thresholds, 0, 3, R / 4 - 1)).toBe(0);
    expect(sampleEdge(thresholds, 0, 3, R / 4)).toBe(1);
    expect(sampleEdge(thresholds, 0, 3, (3 * R) / 4 - 1)).toBe(1);
    expect(sampleEdge(thresholds, 0, 3, (3 * R) / 4)).toBe(2);
    expect(sampleEdge(thresholds, 0, 3, 0)).toBe(0);
    expect(sampleEdge(thresholds, 0, 3, R - 1)).toBe(2);
  });

  it('respects a nonzero start offset', () => {
    const big = new Uint32Array([7, 7, R / 2, R]);
    expect(sampleEdge(big, 2, 2, R / 2 - 1)).toBe(0);
    expect(sampleEdge(big, 2, 2, R / 2)).toBe(1);
  });
});

describe('PB-THR-3 zero-probability actions', () => {
  it('zeros at the start, middle and end (including trailing zeros) get mass 0 and are never sampled', () => {
    const p = [0, 0.5, 0, 0.5, 0, 0];
    const { thresholds, m } = check(logs(p), logs(p));
    expect(m).toEqual([0, R / 2, 0, R / 2, 0, 0]);
    expect(sampleEdge(thresholds, 0, 6, 0)).toBe(1);
    expect(sampleEdge(thresholds, 0, 6, R / 2 - 1)).toBe(1);
    expect(sampleEdge(thresholds, 0, 6, R / 2)).toBe(3);
    expect(sampleEdge(thresholds, 0, 6, R - 1)).toBe(3);
  });

  it('a single positive action takes all of R', () => {
    const { m } = check(logs([0, 0, 1, 0]), logs([0, 0, 1, 0]));
    expect(m).toEqual([0, 0, R, 0]);
  });
});

describe('PB-THR-4 concentrated distributions keep full support', () => {
  it('actions with probability 1e-15 keep mass ≥ 1', () => {
    const p = [1e-15, 1 - 5e-15, 1e-15, 1e-15, 1e-15, 1e-15];
    const { m } = check(logs(p), logs(p));
    m.forEach((mass, a) => expect(mass).toBe(a === 1 ? R - 5 : 1));
  });

  it('a proposal whose exp underflows to 0 but whose log is finite keeps mass ≥ 1', () => {
    const logp = [0, -2000, -1e4];
    const { m } = check(logp, logp);
    expect(m).toEqual([R - 2, 1, 1]);
  });
});

describe('PB-THR-5 218 edges', () => {
  it('uniform over 218 actions', () => {
    const p = new Array<number>(218).fill(1 / 218);
    const { m } = check(logs(p), logs(p));
    m.forEach((mass) => expect(Math.abs(mass - R / 218)).toBeLessThanOrEqual(1));
  });
});

describe('PB-RNG-1/2 counter-based draws', () => {
  it('drawU(hash32(seed), c) is the c-th 24-bit draw of createRng(seed)', () => {
    for (const seed of [0, 1, 565, 0xffffffff]) {
      const rng = createRng(seed);
      for (let c = 0; c < 100; c++) expect(drawU(hash32(seed), c)).toBe(rng() * R);
    }
  });

  it('counter = (i·N + n)·D + t, with (i + 1)·N·D = 2^32 accepted and larger rejected', () => {
    expect(drawCounter(2, 3, 5, 1, 4)).toBe((2 * 3 + 1) * 5 + 4);
    expect(() => assertCounterRange(1, 2 ** 15, 2 ** 16)).not.toThrow();
    expect(drawCounter(1, 2 ** 15, 2 ** 16, 2 ** 15 - 1, 2 ** 16 - 1)).toBe(2 ** 32 - 1);
    expect(() => assertCounterRange(1, 2 ** 15, 2 ** 16 + 1)).toThrow(expect.objectContaining({ code: 'rng-range' }));
    expect(() => assertCounterRange(2, 2 ** 15, 2 ** 16)).toThrow(expect.objectContaining({ code: 'rng-range' }));
  });

  it('distinct counters give distinct draw inputs (hash32 is a bijection)', () => {
    const key = hash32(565);
    const seen = new Set<number>();
    for (let c = 0; c < 10_000; c++) seen.add(hash32((key ^ c) >>> 0));
    expect(seen.size).toBe(10_000);
  });
});

describe('PB-DEPTH-1 maximum traversal depth', () => {
  it('a walk of exactly D steps passes and D + 1 raises depth-overflow', () => {
    const flat = chainTree(10);
    const ok = selectOnCpu({ tree: flat, dirty: [], iteration: 0, particles: 3, maxDepth: 10, key: 1 });
    expect(Array.from(ok.lengths)).toEqual([10, 10, 10]);
    expect(Array.from(ok.paths.slice(0, 10))).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(() => selectOnCpu({ tree: flat, dirty: [], iteration: 0, particles: 3, maxDepth: 9, key: 1 })).toThrow(
      expect.objectContaining({ code: 'depth-overflow' }),
    );
  });
});
