/**
 * The improved policy of one node, in float64 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §3 B2, §12.1–§12.2)
 *
 * Completed Q (PMCTS v4 Eqs. 45–47; MCTX qtransforms.py:155-194), min–max rescale to [0, 1] (MCTX qtransforms.py:148-152),
 * β = (c_visit + max_a M(s,a))·c_scale (Table 1), target π = I_reg(π_θ, q) ∝ π_θ·exp(β·q̃) (Eq. 2), and the ideal proposal
 * π̂ ∝ π^(1/η) (Eq. 7). Every q is from the perspective of the side to move at the node (B1)
 */

import { PMCTS_C_SCALE, PMCTS_C_VISIT, RESCALE_EPSILON } from './config.js';
import { PmctsError } from './errors.js';

/** A child's statistics as seen from its parent: q(s,a) = −v(child) (B1), and M(s,a) = M(child) */
export interface ChildStats {
  readonly q: number;
  readonly visits: number;
}

export interface NodePolicyInput {
  /** π_θ(·|s) over the node's edges, in edge order */
  readonly priors: readonly number[];
  /** v_φ(s), or the exact value of a terminal node, from the side to move at s */
  readonly rawValue: number;
  /** One entry per edge: null when the edge has no child (M(s,a) = 0) */
  readonly children: readonly (ChildStats | null)[];
  readonly eta: number;
}

export interface NodePolicy {
  /** v_mix(s), Eq. 46 */
  readonly vMix: number;
  /** Completed Q, Eq. 45 */
  readonly completedQ: readonly number[];
  /** Completed Q rescaled to [0, 1] */
  readonly rescaledQ: readonly number[];
  /** β_i(s) */
  readonly beta: number;
  /** log π_i(a|s), the target; −Infinity exactly when π_θ(a|s) = 0 */
  readonly logTarget: readonly number[];
  /** log π̂_i(a|s), the ideal (unquantized) proposal; −Infinity exactly when π_θ(a|s) = 0 */
  readonly logProposal: readonly number[];
}

/** log Σ exp(x), with −Infinity entries contributing nothing; −Infinity for an all −Infinity input */
export function logSumExp(xs: readonly number[]): number {
  let max = -Infinity;
  for (const x of xs) if (x > max) max = x;
  if (max === -Infinity) return -Infinity;
  let sum = 0;
  for (const x of xs) if (x !== -Infinity) sum += Math.exp(x - max);
  return max + Math.log(sum);
}

/** x − logSumExp(x): log of a softmax */
export function logSoftmax(xs: readonly number[]): number[] {
  const z = logSumExp(xs);
  if (!Number.isFinite(z)) throw new PmctsError('invariant-violation', 'logSoftmax of a vector without finite entries');
  return xs.map((x) => (x === -Infinity ? -Infinity : x - z));
}

/** v_mix(s), Eq. 46: (v_φ(s) + Σ_a M(s,a) · Σ_{visited} π_θ q / Σ_{visited} π_θ) / (1 + Σ_a M(s,a)) */
export function mixedValue(priors: readonly number[], rawValue: number, children: readonly (ChildStats | null)[]): number {
  let sumVisits = 0;
  let sumPrior = 0;
  let sumPriorQ = 0;
  children.forEach((child, a) => {
    if (child === null) return;
    const prior = priors[a]!;
    // A child exists only if its edge was sampled, which needs π_i > 0, i.e. π_θ > 0 (§12.1, in place of MCTX's tiny clamp)
    if (!(prior > 0)) throw new PmctsError('invariant-violation', `Visited edge ${a} has prior ${prior}`);
    sumVisits += child.visits;
    sumPrior += prior;
    sumPriorQ += prior * child.q;
  });
  if (sumVisits === 0) return rawValue;
  return (rawValue + sumVisits * (sumPriorQ / sumPrior)) / (sumVisits + 1);
}

export function nodePolicy(input: NodePolicyInput): NodePolicy {
  const { priors, rawValue, children, eta } = input;
  const k = priors.length;
  if (k === 0 || children.length !== k) {
    throw new PmctsError('invariant-violation', `nodePolicy needs one child entry per edge (${children.length} for ${k})`);
  }
  if (!(eta > 0) || !Number.isFinite(eta)) throw new PmctsError('invalid-options', `η must be finite and positive, received ${eta}`);

  const vMix = mixedValue(priors, rawValue, children);
  const completedQ = children.map((child) => (child === null ? vMix : child.q));
  let min = Infinity;
  let max = -Infinity;
  for (const q of completedQ) {
    if (q < min) min = q;
    if (q > max) max = q;
  }
  const range = Math.max(max - min, RESCALE_EPSILON);
  const rescaledQ = completedQ.map((q) => (q - min) / range);
  let maxVisits = 0;
  for (const child of children) if (child !== null && child.visits > maxVisits) maxVisits = child.visits;
  const beta = (PMCTS_C_VISIT + maxVisits) * PMCTS_C_SCALE;

  const logits = priors.map((prior, a) => {
    if (!(prior >= 0) || !Number.isFinite(prior)) throw new PmctsError('invariant-violation', `Prior ${a} is ${prior}`);
    return prior === 0 ? -Infinity : Math.log(prior) + beta * rescaledQ[a]!;
  });
  const logTarget = logSoftmax(logits);
  const logProposal = logSoftmax(logits.map((l) => (l === -Infinity ? -Infinity : l / eta)));
  return Object.freeze({ vMix, completedQ, rescaledQ, beta, logTarget, logProposal });
}
