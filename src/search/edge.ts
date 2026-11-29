/**
 * Immutable edge statistics for one action a of one state s
 *
 * AGZ Methods › Search Algorithm (preprint p. 25) gives each edge the statistics {N(s,a), W(s,a), Q(s,a), P(s,a)}
 * This module stores only P, N, and W, and derives Q = W / N on demand
 * Storing Q as well would duplicate state that could drift out of agreement with W / N, so the invariant holds by construction instead
 *
 * Every value inside W is from the perspective of the player to move at s, the parent of the edge
 * Under that convention Q(s,a) answers how good it was for the player choosing a, which is what argmax selection at s needs
 */

import { SearchError, assertFiniteNumber, assertUnitValue } from './errors.js';
import { assertPrior } from './priors.js';

/**
 * Statistics of edge (s, a)
 *
 * Invariants enforced by createEdgeStats and re-checked by every function that consumes an edge
 * prior is finite and in [0, 1]
 * visits is a safe nonnegative integer
 * totalValue is finite and |totalValue| ≤ visits, because it is a sum of `visits` values from [-1, 1]
 * visits = 0 implies totalValue = 0, because nothing has been backed up yet
 */
export interface EdgeStats {
  /** P(s,a), the prior probability of selecting a at s */
  readonly prior: number;
  /** N(s,a), the number of completed backups through this edge */
  readonly visits: number;
  /** W(s,a), the sum of backed-up values, each from the parent player's perspective */
  readonly totalValue: number;
}

/**
 * Validates and freezes edge statistics
 *
 * The bound |W| ≤ N needs no tolerance even after many float64 additions
 * Each partial sum of k values from [-1, 1] has exact magnitude at most k, and k is exactly representable
 * Round-to-nearest is monotone, so the rounded partial sum also has magnitude at most k, and induction carries this to every k
 *
 * @throws SearchError with code 'invalid-number', 'invalid-prior', 'invalid-visit-count', or 'inconsistent-statistics'
 */
export function createEdgeStats(stats: EdgeStats): EdgeStats {
  assertEdgeStats(stats);
  return Object.freeze({ prior: stats.prior, visits: stats.visits, totalValue: stats.totalValue });
}

/**
 * Statistics of a freshly expanded edge, N = W = 0 and P = p_a
 *
 * This is the initialization in AGZ › "Expand and evaluate (Figure 2b)" (preprint p. 26), which also sets Q = 0
 * Here Q is not stored, and the value used for an unvisited edge during selection is chosen explicitly by the caller
 */
export function initialEdgeStats(prior: number): EdgeStats {
  return createEdgeStats({ prior, visits: 0, totalValue: 0 });
}

/**
 * Q(s,a) = W(s,a) / N(s,a) for a visited edge
 *
 * Q of an unvisited edge is not a property of the edge, since 0 / 0 is undefined
 * Selection supplies that value through PuctOptions.unvisitedValue instead
 *
 * @throws SearchError with code 'inconsistent-statistics' when N(s,a) = 0
 */
export function meanActionValue(stats: EdgeStats): number {
  assertEdgeStats(stats);
  if (stats.visits === 0) {
    throw new SearchError('inconsistent-statistics', 'Q(s,a) is undefined for an unvisited edge');
  }
  return stats.totalValue / stats.visits;
}

/**
 * Applies one backup to an edge: N ← N + 1 and W ← W + value
 *
 * This is the update in AGZ › "Backup (Figure 2c)" (preprint p. 26)
 * The value must already be expressed from the perspective of the player to move at the parent state s
 * backupPath performs that perspective transformation and is the intended caller
 *
 * @param stats - Current edge statistics, which are not modified
 * @param valueForParent - Backed-up value in [-1, 1] from the parent player's perspective
 * @returns New frozen statistics
 * @throws SearchError with code 'invalid-value', 'invalid-number', or any createEdgeStats code
 */
export function applyEdgeBackup(stats: EdgeStats, valueForParent: number): EdgeStats {
  assertEdgeStats(stats);
  assertUnitValue(valueForParent, 'Backed-up value');
  return createEdgeStats({
    prior: stats.prior,
    visits: stats.visits + 1,
    totalValue: stats.totalValue + valueForParent,
  });
}

/**
 * The statistics batched search scores an edge with while `losses` of its walks await evaluation
 *
 * Each pending walk counts as one visit worth −1 to the player choosing the edge; the result is never backed up
 *
 * @throws SearchError with code 'invalid-visit-count' unless losses is a nonnegative safe integer
 */
export function applyVirtualLoss(stats: EdgeStats, losses: number): EdgeStats {
  assertEdgeStats(stats);
  if (!Number.isSafeInteger(losses) || losses < 0) {
    throw new SearchError('invalid-visit-count', `Virtual losses must be a nonnegative safe integer, received ${losses}`);
  }
  return createEdgeStats({ prior: stats.prior, visits: stats.visits + losses, totalValue: stats.totalValue - losses });
}

/**
 * Checks every EdgeStats invariant without copying
 *
 * @throws SearchError with code 'invalid-number', 'invalid-prior', 'invalid-visit-count', or 'inconsistent-statistics'
 */
export function assertEdgeStats(stats: unknown): asserts stats is EdgeStats {
  if (typeof stats !== 'object' || stats === null) {
    throw new SearchError('inconsistent-statistics', `Edge statistics must be an object, received ${String(stats)}`);
  }
  const { prior, visits, totalValue } = stats as Partial<Record<keyof EdgeStats, unknown>>;
  assertPrior(prior, 'P(s,a)');
  assertFiniteNumber(visits, 'N(s,a)');
  // Safe integers guarantee that N + 1 is exact and that distinct counts never round to the same float
  if (!Number.isSafeInteger(visits) || visits < 0) {
    throw new SearchError('invalid-visit-count', `N(s,a) must be a nonnegative safe integer, received ${visits}`);
  }
  assertFiniteNumber(totalValue, 'W(s,a)');
  if (visits === 0 && totalValue !== 0) {
    throw new SearchError('inconsistent-statistics', `W(s,a) must be 0 when N(s,a) = 0, received ${totalValue}`);
  }
  if (Math.abs(totalValue) > visits) {
    throw new SearchError(
      'inconsistent-statistics',
      `|W(s,a)| = ${Math.abs(totalValue)} exceeds N(s,a) = ${visits}, so some backed-up value was outside [-1, 1]`,
    );
  }
}
