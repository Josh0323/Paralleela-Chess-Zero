/**
 * Exploration coefficients that multiply P(s,a) √n / (1 + N(s,a)) in the PUCT bonus
 *
 * Two schedules are exposed under separate names because the cited sources disagree and neither replaces the other
 * 'constant' is AGZ's c_puct, a fixed scalar (preprint p. 26), whose value AGZ does not publish
 * 'pmcts-dynamic' is the growing coefficient of AZ18 (Methods › Search, p. 17) and MuZero App. B Eq. (2); PMCTS v4 restates it as Eqs. (40) and (54) for its PUCT baselines. The kind name is historical
 * No default for either is exported, so every caller must state its coefficient deliberately
 */

import { SearchError, assertFiniteNumber } from './errors.js';

/** AGZ constant-coefficient PUCT, with c_puct > 0 chosen by the caller */
export interface ConstantExploration {
  readonly kind: 'constant';
  readonly cPuct: number;
}

/**
 * C(n) = c_init + log((n + c_base + 1) / c_base): AZ18 p. 17 and MuZero App. B Eq. (2), restated by PMCTS v4 Eqs. (40) and (54)
 *
 * The papers write "log" without a base; the natural logarithm matches mctx (`jnp.log`)
 * selectPuctAction evaluates it with n = Σ_b N(s,b), exactly as MuZero Eq. (2) does; PMCTS and mctx count a node's own expansion (1 + Σ_b N), so this is not PMCTS's baseline PUCT
 */
export interface PmctsDynamicExploration {
  readonly kind: 'pmcts-dynamic';
  readonly cInit: number;
  readonly cBase: number;
}

export type ExplorationSchedule = ConstantExploration | PmctsDynamicExploration;

/**
 * c_init = 1.25 and c_base = 19652, as published in MuZero App. B (p. 12) and reused in PMCTS v4 Table 1 (p. 34) for its Virtual Loss / Virtual Mean baselines
 *
 * Every inspected source pairs these constants with values on a [0, 1] scale; the Milestone 1 baseline applies them to Q in [−1, 1], a project configuration (PAPER_TRACEABILITY.md, Deviation 10)
 * The identifier name is historical; renaming is deferred to a separate reviewed change
 */
export const PMCTS_V4_TABLE1_PUCT: PmctsDynamicExploration = Object.freeze({
  kind: 'pmcts-dynamic',
  cInit: 1.25,
  cBase: 19652,
});

/**
 * Evaluates the exploration coefficient for a state whose edges have n total visits
 *
 * For 'constant' the result is c_puct regardless of n
 * For 'pmcts-dynamic' the result is c_init + ln(1 + (n + 1) / c_base), algebraically equal to AZ18's C(s) and MuZero Eq. (2)'s coefficient
 * log1p avoids the cancellation in ln((n + c_base + 1) / c_base) when n + 1 is tiny relative to c_base
 * A finite c_base below about (n + 1) / Number.MAX_VALUE makes the quotient (n + 1) / c_base overflow even though its logarithm is finite
 * In that case ln(n + 1) − ln(c_base) is used, which equals ln(1 + x) up to ln(1 + 1/x) with 1/x below 2^-1023, far under float64 rounding
 * The logarithmic term is therefore at most ln(2^53) − ln(2^-1074) ≈ 781.2, and adding it to any finite c_init cannot overflow float64
 *
 * The caller supplies n, and selectPuctAction always passes Σ_b N(s,b), the count AGZ (p. 26) and MuZero Eq. (2) use
 * PMCTS v4 sets a newly expanded node's count to 1 (§3.3, after Eq. (9)) and mctx uses node_visits = 1 + Σ_b N(s,b), so their counts exceed this n by 1
 * Evaluating the coefficient with Σ_b N(s,b) therefore matches MuZero, not PMCTS or mctx
 *
 * @param schedule - Validated by this function
 * @param parentVisits - Nonnegative safe integer n
 * @returns A finite coefficient
 * @throws SearchError with code 'invalid-exploration', 'invalid-number', or 'invalid-visit-count'
 * @throws SearchError with code 'non-finite-result' if the coefficient is not finite, which the bound above shows cannot happen for validated inputs
 */
export function explorationCoefficient(schedule: ExplorationSchedule, parentVisits: number): number {
  assertExplorationSchedule(schedule);
  assertFiniteNumber(parentVisits, 'Parent visit count');
  if (!Number.isSafeInteger(parentVisits) || parentVisits < 0) {
    throw new SearchError('invalid-visit-count', `Parent visit count must be a nonnegative safe integer, received ${parentVisits}`);
  }
  if (schedule.kind === 'constant') {
    return schedule.cPuct;
  }
  const ratio = (parentVisits + 1) / schedule.cBase;
  const growth = Number.isFinite(ratio) ? Math.log1p(ratio) : Math.log(parentVisits + 1) - Math.log(schedule.cBase);
  const coefficient = schedule.cInit + growth;
  if (!Number.isFinite(coefficient)) {
    throw new SearchError('non-finite-result', `Exploration coefficient is not finite for n = ${parentVisits}`);
  }
  return coefficient;
}

/**
 * Checks that an exploration schedule is well-formed
 *
 * c_puct, c_init, and c_base must be finite and strictly positive
 * A nonpositive coefficient would remove or invert the prior-weighted bonus, which is no longer PUCT
 * A nonpositive c_base would make the logarithm undefined or negative
 *
 * @throws SearchError with code 'invalid-exploration' or 'invalid-number'
 */
export function assertExplorationSchedule(schedule: unknown): asserts schedule is ExplorationSchedule {
  if (typeof schedule !== 'object' || schedule === null) {
    throw new SearchError('invalid-exploration', `Exploration schedule must be an object, received ${String(schedule)}`);
  }
  const raw = schedule as { kind?: unknown; cPuct?: unknown; cInit?: unknown; cBase?: unknown };
  if (raw.kind === 'constant') {
    assertPositive(raw.cPuct, 'c_puct');
    return;
  }
  if (raw.kind === 'pmcts-dynamic') {
    assertPositive(raw.cInit, 'c_init');
    assertPositive(raw.cBase, 'c_base');
    return;
  }
  throw new SearchError('invalid-exploration', `Unknown exploration schedule kind: ${String(raw.kind)}`);
}

function assertPositive(value: unknown, what: string): void {
  assertFiniteNumber(value, what);
  if (!(value > 0)) {
    throw new SearchError('invalid-exploration', `${what} must be strictly positive, received ${value}`);
  }
}
