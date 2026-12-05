// The improved policy of one node, in float64: completed Q (Eqs. 45–47), min–max rescaled to [0, 1],
// β = (c_visit + max M)·c_scale, target π ∝ π_θ·exp(β·q̃) (Eq. 2) and proposal π̂ ∝ π^(1/η) (Eq. 7)
// Every q is from the side to move at the node

import { PMCTS_C_SCALE, PMCTS_C_VISIT, RESCALE_EPSILON } from './config.js';

/** As seen from the parent: q = −v(child), visits = M(child) */
export interface ChildStats {
  readonly q: number;
  readonly visits: number;
}

export interface NodePolicyInput {
  readonly priors: readonly number[];
  readonly rawValue: number;
  /** null for an edge without a child */
  readonly children: readonly (ChildStats | null)[];
  readonly eta: number;
}

export interface NodePolicy {
  /** log π, −Infinity exactly where the prior is 0 */
  readonly logTarget: readonly number[];
  /** log π̂, −Infinity exactly where the prior is 0 */
  readonly logProposal: readonly number[];
}

/** log Σ exp(x), skipping −Infinity entries */
export function logSumExp(xs: readonly number[]): number {
  let max = -Infinity;
  for (const x of xs) if (x > max) max = x;
  if (max === -Infinity) return -Infinity;
  let sum = 0;
  for (const x of xs) if (x !== -Infinity) sum += Math.exp(x - max);
  return max + Math.log(sum);
}

function logSoftmax(xs: readonly number[]): number[] {
  const z = logSumExp(xs);
  return xs.map((x) => (x === -Infinity ? -Infinity : x - z));
}

// v_mix, Eq. 46: (v + Σ M · Σ_visited π_θ q / Σ_visited π_θ) / (1 + Σ M)
function mixedValue(priors: readonly number[], rawValue: number, children: readonly (ChildStats | null)[]): number {
  let sumVisits = 0;
  let sumPrior = 0;
  let sumPriorQ = 0;
  children.forEach((child, a) => {
    if (child === null) return;
    const prior = priors[a]!;
    sumVisits += child.visits;
    sumPrior += prior;
    sumPriorQ += prior * child.q;
  });
  if (sumVisits === 0) return rawValue;
  return (rawValue + sumVisits * (sumPriorQ / sumPrior)) / (sumVisits + 1);
}

export function nodePolicy({ priors, rawValue, children, eta }: NodePolicyInput): NodePolicy {
  const vMix = mixedValue(priors, rawValue, children);
  const completedQ = children.map((child) => (child === null ? vMix : child.q));
  let min = Infinity;
  let max = -Infinity;
  for (const q of completedQ) {
    if (q < min) min = q;
    if (q > max) max = q;
  }
  const range = Math.max(max - min, RESCALE_EPSILON);
  let maxVisits = 0;
  for (const child of children) if (child !== null && child.visits > maxVisits) maxVisits = child.visits;
  const beta = (PMCTS_C_VISIT + maxVisits) * PMCTS_C_SCALE;
  const logits = priors.map((prior, a) => (prior === 0 ? -Infinity : Math.log(prior) + beta * ((completedQ[a]! - min) / range)));
  return { logTarget: logSoftmax(logits), logProposal: logSoftmax(logits.map((l) => (l === -Infinity ? -Infinity : l / eta))) };
}
