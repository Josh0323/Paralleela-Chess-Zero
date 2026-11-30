/**
 * Integer proposal thresholds and counter-based draws (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §5.1–§5.2, §12.2)
 *
 * The CPU turns the ideal proposal π̂ (float64) into integer thresholds once; the CPU and GPU selectors then sample only by integer
 * comparison, so they agree exactly. The quantized proposal q̂(a) = (T_a − T_{a−1})/R is the distribution actually sampled; it keeps
 * the target's support but does not reproduce π̂ exactly (§12.2). Importance weights therefore use π_i/q̂
 */

import { hash32 } from '../engine/rng.js';
import { THRESHOLD_RESOLUTION } from './config.js';
import { PmctsError } from './errors.js';

const R = THRESHOLD_RESOLUTION;
const TWO_32 = 4_294_967_296;

export interface QuantizedProposal {
  /** T_a per edge: edge a owns the draws [T_{a−1}, T_a), with T_{−1} = 0 and T_{K−1} = R */
  readonly thresholds: Uint32Array;
  /** log q̂(a), −Infinity for zero-mass edges */
  readonly logQuantized: readonly number[];
}

/**
 * §5.1: positive edges (finite log π_i) get mass ≥ 1, zero-probability edges get mass 0, and the masses sum to R
 *
 * @param logTarget - log π_i(·|s); decides the support
 * @param logProposal - log π̂_i(·|s); decides the cumulative positions
 */
export function quantizeProposal(logTarget: readonly number[], logProposal: readonly number[]): QuantizedProposal {
  const k = logTarget.length;
  if (k === 0 || logProposal.length !== k) throw new PmctsError('invariant-violation', 'quantizeProposal needs equal, nonempty inputs');
  const positive = logTarget.map((l) => Number.isFinite(l));
  if (positive.some((p, a) => p !== Number.isFinite(logProposal[a]!))) {
    throw new PmctsError('invariant-violation', 'Target and proposal supports differ');
  }
  let lastPositive = -1;
  positive.forEach((p, a) => {
    if (p) lastPositive = a;
  });
  if (lastPositive < 0) throw new PmctsError('invariant-violation', 'A node policy has no positive action');
  const positivesAfter = new Array<number>(k).fill(0);
  for (let a = k - 2; a >= 0; a--) positivesAfter[a] = positivesAfter[a + 1]! + (positive[a + 1] ? 1 : 0);

  const thresholds = new Uint32Array(k);
  let cumulative = 0;
  let previous = 0;
  for (let a = 0; a < k; a++) {
    if (positive[a]) cumulative += Math.exp(logProposal[a]!);
    let t: number;
    if (!positive[a]) t = previous;
    else if (a === lastPositive) t = R;
    else t = Math.min(Math.max(Math.round(cumulative * R), previous + 1), R - positivesAfter[a]!);
    thresholds[a] = t;
    previous = t;
  }
  const logQuantized = Array.from(thresholds, (t, a) => {
    const mass = t - (a === 0 ? 0 : thresholds[a - 1]!);
    return mass === 0 ? -Infinity : Math.log(mass / R);
  });
  return Object.freeze({ thresholds, logQuantized });
}

/**
 * The u32 counter of draw (iteration i, particle n, step t): (i·N + n)·D + t (§5.2)
 *
 * @throws PmctsError 'rng-range' unless (i + 1)·N·D ≤ 2^32, which makes every counter of iteration i distinct and below 2^32
 */
export function drawCounter(iteration: number, particles: number, maxDepth: number, particle: number, step: number): number {
  assertCounterRange(iteration, particles, maxDepth);
  if (!(particle >= 0 && particle < particles && step >= 0 && step < maxDepth)) {
    throw new PmctsError('invariant-violation', `Draw (${particle}, ${step}) is outside N = ${particles}, D = ${maxDepth}`);
  }
  return (iteration * particles + particle) * maxDepth + step;
}

/** @throws PmctsError 'rng-range' when (iteration + 1)·N·D > 2^32 */
export function assertCounterRange(iteration: number, particles: number, maxDepth: number): void {
  if ((iteration + 1) * particles * maxDepth > TWO_32) {
    throw new PmctsError('rng-range', `Iteration ${iteration} with N = ${particles}, D = ${maxDepth} exceeds the 2^32 draw counter range`);
  }
}

/** u = hash32(key ^ counter) >>> 8 ∈ [0, 2^24); the WGSL kernel computes the same bits */
export function drawU(key: number, counter: number): number {
  return hash32((key ^ counter) >>> 0) >>> 8;
}

/** The smallest edge a (relative to start) with u < T_a; T_{K−1} = R > u guarantees one */
export function sampleEdge(thresholds: Uint32Array, start: number, count: number, u: number): number {
  for (let a = 0; a < count - 1; a++) if (u < thresholds[start + a]!) return a;
  return count - 1;
}
