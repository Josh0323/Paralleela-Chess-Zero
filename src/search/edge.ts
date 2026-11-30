import { SearchError, assertFiniteNumber, assertUnitValue } from './errors.js';
import { assertPrior } from './priors.js';

// Q = W / N is derived rather than stored, so it can never drift out of agreement with W and N
export interface EdgeStats {
  /** P(s,a) */
  readonly prior: number;
  /** N(s,a), the number of completed backups through this edge */
  readonly visits: number;
  /** W(s,a), the sum of backed-up values, each from the perspective of the player to move at the parent */
  readonly totalValue: number;
}

export function createEdgeStats(stats: EdgeStats): EdgeStats {
  assertEdgeStats(stats);
  return Object.freeze({ prior: stats.prior, visits: stats.visits, totalValue: stats.totalValue });
}

export function initialEdgeStats(prior: number): EdgeStats {
  return createEdgeStats({ prior, visits: 0, totalValue: 0 });
}

// Q of an unvisited edge is undefined; selection uses PuctOptions.unvisitedValue instead
export function meanActionValue(stats: EdgeStats): number {
  assertEdgeStats(stats);
  if (stats.visits === 0) {
    throw new SearchError('inconsistent-statistics', 'Q(s,a) is undefined for an unvisited edge');
  }
  return stats.totalValue / stats.visits;
}

// valueForParent must already be from the parent player's perspective; backupPath does that conversion
export function applyEdgeBackup(stats: EdgeStats, valueForParent: number): EdgeStats {
  assertEdgeStats(stats);
  assertUnitValue(valueForParent, 'Backed-up value');
  return createEdgeStats({
    prior: stats.prior,
    visits: stats.visits + 1,
    totalValue: stats.totalValue + valueForParent,
  });
}

// Each pending walk counts as one visit worth −1 to the player choosing the edge; it is never backed up
export function applyVirtualLoss(stats: EdgeStats, losses: number): EdgeStats {
  assertEdgeStats(stats);
  if (!Number.isSafeInteger(losses) || losses < 0) {
    throw new SearchError('invalid-visit-count', `Virtual losses must be a nonnegative safe integer, received ${losses}`);
  }
  return createEdgeStats({ prior: stats.prior, visits: stats.visits + losses, totalValue: stats.totalValue - losses });
}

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
  // No float tolerance needed: a sum of k values in [-1, 1] always rounds to magnitude at most k
  if (Math.abs(totalValue) > visits) {
    throw new SearchError(
      'inconsistent-statistics',
      `|W(s,a)| = ${Math.abs(totalValue)} exceeds N(s,a) = ${visits}, so some backed-up value was outside [-1, 1]`,
    );
  }
}
