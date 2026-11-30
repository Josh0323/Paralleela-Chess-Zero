// score(s,a) = Q(s,a) + C · P(s,a) · √(Σ_b N(s,b)) / (1 + N(s,a)), with Q from the perspective of the player choosing a

import { compareMoveIds, type MoveId } from '../chess/move.js';
import { assertEdgeStats, type EdgeStats } from './edge.js';
import { SearchError, assertUnitValue } from './errors.js';
import { assertExplorationSchedule, explorationCoefficient, type ExplorationSchedule } from './exploration.js';
import { validatePriorDistribution } from './priors.js';

export interface ActionEdge {
  readonly action: MoveId;
  readonly stats: EdgeStats;
}

export interface PuctOptions {
  readonly exploration: ExplorationSchedule;
  /** Q for an edge with N = 0, from the parent player's perspective; 0 reproduces AlphaGo Zero */
  readonly unvisitedValue: number;
}

export interface PuctScore {
  readonly action: MoveId;
  /** Q(s,a), or unvisitedValue when N(s,a) = 0 */
  readonly q: number;
  readonly u: number;
  readonly score: number;
}

export interface PuctSelection {
  readonly action: MoveId;
  /** Position of the selected edge in the input array */
  readonly index: number;
  readonly parentVisits: number;
  readonly coefficient: number;
  /** In input order */
  readonly scores: readonly PuctScore[];
}

// Counts completed backups only, so a freshly expanded state has total 0 (never n + 1)
export function parentVisitCount(edges: readonly ActionEdge[]): number {
  let total = 0;
  for (const edge of edges) {
    assertEdgeStats(edge.stats);
    total += edge.stats.visits;
  }
  if (!Number.isSafeInteger(total)) {
    throw new SearchError('invalid-visit-count', `Parent visit total ${total} exceeds the exact integer range`);
  }
  return total;
}

export function scorePuctEdges(edges: readonly ActionEdge[], options: PuctOptions): readonly PuctScore[] {
  return evaluate(edges, options).scores;
}

// Ties go to the larger prior, then the smaller MoveId, so the result does not depend on edge order
// With Σ N = 0 every U is 0, so the first selection takes the highest-prior move
export function selectPuctAction(edges: readonly ActionEdge[], options: PuctOptions): PuctSelection {
  const { scores, parentVisits, coefficient } = evaluate(edges, options);
  let best = 0;
  for (let i = 1; i < scores.length; i++) {
    if (outranks(scores[i]!, edges[i]!.stats.prior, scores[best]!, edges[best]!.stats.prior)) {
      best = i;
    }
  }
  return Object.freeze({ action: scores[best]!.action, index: best, parentVisits, coefficient, scores });
}

// Exact float comparison: a tolerance-based tie would not be transitive and could depend on input order
function outranks(a: PuctScore, priorA: number, b: PuctScore, priorB: number): boolean {
  if (a.score !== b.score) return a.score > b.score;
  if (priorA !== priorB) return priorA > priorB;
  return compareMoveIds(a.action, b.action) < 0;
}

function evaluate(
  edges: readonly ActionEdge[],
  options: PuctOptions,
): { scores: readonly PuctScore[]; parentVisits: number; coefficient: number } {
  if (!Array.isArray(edges) || edges.length === 0) {
    throw new SearchError('empty-action-set', 'PUCT selection needs at least one edge');
  }
  if (typeof options !== 'object' || options === null) {
    throw new SearchError('invalid-exploration', 'PUCT options must be an object');
  }
  assertExplorationSchedule(options.exploration);
  assertUnitValue(options.unvisitedValue, 'unvisitedValue');

  const seen = new Set<string>();
  for (const edge of edges) {
    if (typeof edge !== 'object' || edge === null || typeof edge.action !== 'string') {
      throw new SearchError('inconsistent-statistics', 'Each edge must be an object with a string action');
    }
    assertEdgeStats(edge.stats);
    if (seen.has(edge.action)) {
      throw new SearchError('duplicate-action', `Duplicate action ${edge.action}`);
    }
    seen.add(edge.action);
  }
  validatePriorDistribution(edges.map((edge) => edge.stats.prior));

  const parentVisits = parentVisitCount(edges);
  const coefficient = explorationCoefficient(options.exploration, parentVisits);
  const sqrtParent = Math.sqrt(parentVisits);

  const scores = edges.map((edge): PuctScore => {
    const { prior, visits, totalValue } = edge.stats;
    const q = visits === 0 ? options.unvisitedValue : totalValue / visits;
    // P · √n / (1 + N) is at most about 9.5e7, so multiplying by C last overflows only when U itself does
    const u = coefficient * ((prior * sqrtParent) / (1 + visits));
    if (!Number.isFinite(u)) {
      throw new SearchError('non-finite-result', `Exploration bonus for ${edge.action} overflows float64 with coefficient ${coefficient}`);
    }
    const score = q + u;
    if (!Number.isFinite(score)) {
      throw new SearchError('non-finite-result', `PUCT score for ${edge.action} is not finite`);
    }
    return Object.freeze({ action: edge.action, q, u, score });
  });
  return { scores: Object.freeze(scores), parentVisits, coefficient };
}
