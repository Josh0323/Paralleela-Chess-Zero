// The proposal becomes integer thresholds once, on the CPU; both selectors then sample by integer comparison, so they agree exactly
// The quantized q̂(a) = (T_a − T_{a−1})/R is what is actually sampled, so importance weights use π/q̂

import { hash32 } from '../engine/rng.js';
import { THRESHOLD_RESOLUTION } from './config.js';

const R = THRESHOLD_RESOLUTION;
const TWO_32 = 4_294_967_296;

export interface QuantizedProposal {
  /** Edge a owns the draws [T_{a−1}, T_a), with T_{−1} = 0 and T_{K−1} = R */
  readonly thresholds: Uint32Array;
  /** log q̂, −Infinity for zero-mass edges */
  readonly logQuantized: readonly number[];
}

// Edges with a finite log π get mass ≥ 1, the others mass 0, and the masses sum to R; π̂ decides the cumulative positions
export function quantizeProposal(logTarget: readonly number[], logProposal: readonly number[]): QuantizedProposal {
  const k = logTarget.length;
  const positive = logTarget.map((l) => Number.isFinite(l));
  const lastPositive = positive.lastIndexOf(true);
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
  return { thresholds, logQuantized };
}

// Draw t of particle n in iteration i uses counter (i·N + n)·D + t, which must stay below 2^32
export function assertCounterRange(iteration: number, particles: number, maxDepth: number): void {
  if ((iteration + 1) * particles * maxDepth > TWO_32) {
    throw new Error(`Iteration ${iteration} with ${particles} particles and maxDepth ${maxDepth} exceeds the 2^32 draw counters`);
  }
}

/** u = hash32(key ^ counter) >>> 8 ∈ [0, 2^24); the WGSL kernel computes the same bits */
export function drawU(key: number, counter: number): number {
  return hash32((key ^ counter) >>> 0) >>> 8;
}

/** The smallest edge a, from start, with u < T_a */
export function sampleEdge(thresholds: Uint32Array, start: number, count: number, u: number): number {
  for (let a = 0; a < count - 1; a++) if (u < thresholds[start + a]!) return a;
  return count - 1;
}
