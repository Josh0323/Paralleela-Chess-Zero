/**
 * PUCT scoring and deterministic argmax selection over the edges of one state
 *
 * score(s,a) = Q(s,a) + U(s,a), with U(s,a) = C · P(s,a) · √(Σ_b N(s,b)) / (1 + N(s,a))
 * This is AGZ › "Select (Figure 2a)" (preprint p. 26) when C is the constant c_puct
 * It is MuZero App. B Eq. (2) when C is the growing coefficient (AZ18), with n = Σ_b N(s,b); PMCTS v4 Eq. (40) writes the same form with its node count M_i(s), which is 1 + Σ_b N(s,b) in PMCTS and mctx
 * Q(s,a) is from the perspective of the player to move at s, so the maximizing player is always the player choosing a
 */

import { compareMoveIds, type MoveId } from '../chess/move.js';
import { assertEdgeStats, type EdgeStats } from './edge.js';
import { SearchError, assertUnitValue } from './errors.js';
import { assertExplorationSchedule, explorationCoefficient, type ExplorationSchedule } from './exploration.js';
import { validatePriorDistribution } from './priors.js';

/** One outgoing edge of a state, keyed by its canonical UCI identifier */
export interface ActionEdge {
  readonly action: MoveId;
  readonly stats: EdgeStats;
}

/**
 * Parameters for PUCT selection that no cited source fixes for this project
 *
 * unvisitedValue is the Q used for an edge with N(s,a) = 0, from the parent player's perspective
 * AGZ initializes Q(s_L, a) = 0 at expansion (preprint p. 26), and AZG MCTS.py line 115 also scores unvisited edges with Q = 0
 * Passing 0 reproduces that behavior, and other values implement a project-chosen first-play value that no cited paper prescribes
 */
export interface PuctOptions {
  readonly exploration: ExplorationSchedule;
  readonly unvisitedValue: number;
}

/** Decomposition of one edge's PUCT score, useful for diagnostics and for checking fixtures term by term */
export interface PuctScore {
  readonly action: MoveId;
  /** Q(s,a), or unvisitedValue when N(s,a) = 0 */
  readonly q: number;
  /** U(s,a) */
  readonly u: number;
  /** q + u */
  readonly score: number;
}

/** Result of selectPuctAction */
export interface PuctSelection {
  readonly action: MoveId;
  /** Position of the selected edge in the caller's input array */
  readonly index: number;
  readonly parentVisits: number;
  readonly coefficient: number;
  /** Scores in the caller's input order */
  readonly scores: readonly PuctScore[];
}

/**
 * Σ_b N(s,b), the parent visit total under AGZ's definition
 *
 * This counts completed backups through the edges of s, so a freshly expanded state has total 0
 * AZG MCTS.py tracks the same quantity as Ns[s], initialized to 0 at expansion (line 101) and incremented after each child backup (line 135)
 * Selection always uses this sum and never n + 1, which is AGZ's convention for serial PUCT
 *
 * An empty array returns 0, the empty sum, rather than throwing
 * This function only counts visits, and it does not decide whether a state can be searched
 * scorePuctEdges and selectPuctAction reject an empty action set with 'empty-action-set' before they call it
 *
 * @throws SearchError with code 'invalid-visit-count' if the sum leaves the exact integer range
 */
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

/**
 * Computes Q, U, and Q + U for every edge, in input order
 *
 * When Σ_b N(s,b) = 0 every U is exactly 0 because √0 = 0, and every Q equals unvisitedValue, so all scores tie
 * The formula is evaluated as written in that case and tie-breaking in selectPuctAction resolves the choice
 * Every returned q, u, and score is finite
 *
 * @throws SearchError for any malformed edge, action set, prior vector, schedule, or unvisitedValue
 * @throws SearchError with code 'non-finite-result' when a valid but extreme coefficient makes some U exceed the float64 range
 */
export function scorePuctEdges(edges: readonly ActionEdge[], options: PuctOptions): readonly PuctScore[] {
  return evaluate(edges, options).scores;
}

/**
 * Selects argmax_a (Q(s,a) + U(s,a)) with a deterministic tie-break
 *
 * Ties are broken first by larger P(s,a), then by the smaller MoveId under compareMoveIds
 * This tie-break is a project convention, and no cited paper specifies how argmax ties are resolved
 * Scores are compared with exact float64 equality, because a tolerance-based tie would not be transitive and could depend on input order
 * The result is therefore independent of the order of edges in the input array
 *
 * At a state with Σ_b N(s,b) = 0 the tie-break alone decides, so the first selection takes the highest-prior action
 * AZG reaches the same first choice through sqrt(Ns + EPS) on line 115, except that its ties go to the lowest action index
 * AGZ's text does not address this case, so the first-selection rule is attributed to reference code and project convention
 *
 * @throws SearchError for any malformed edge, action set, prior vector, schedule, or unvisitedValue
 * @throws SearchError with code 'non-finite-result' when a valid but extreme coefficient makes some U exceed the float64 range
 */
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

// Strict total order on (score descending, prior descending, MoveId ascending), so the maximum is unique and order-independent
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
    // Two edges with one identifier would split N(s,a) for a single move and double its prior mass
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
    // 1 + N(s,a) ≥ 1, so the bonus never divides by zero even for unvisited edges
    // P · √n / (1 + N) is at most √(2^53) ≈ 9.5e7, so computing it before multiplying by C cannot overflow
    // Multiplying by C last means U overflows only when U itself reaches the float64 limit up to rounding, not when C · P · √n alone does
    const u = coefficient * ((prior * sqrtParent) / (1 + visits));
    if (!Number.isFinite(u)) {
      throw new SearchError('non-finite-result', `Exploration bonus for ${edge.action} overflows float64 with coefficient ${coefficient}`);
    }
    const score = q + u;
    // |q| ≤ 1 cannot carry a finite u past the overflow threshold, so this check guards the finite-score postcondition defensively
    if (!Number.isFinite(score)) {
      throw new SearchError('non-finite-result', `PUCT score for ${edge.action} is not finite`);
    }
    return Object.freeze({ action: edge.action, q, u, score });
  });
  return { scores: Object.freeze(scores), parentVisits, coefficient };
}
