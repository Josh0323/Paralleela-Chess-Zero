import { SearchError, assertFiniteNumber } from './errors.js';

// AlphaGo Zero's fixed c_puct
export interface ConstantExploration {
  readonly kind: 'constant';
  readonly cPuct: number;
}

// C(n) = c_init + ln((n + c_base + 1) / c_base), the growing coefficient of AlphaZero and MuZero, with n = Σ_b N(s,b)
export interface MuZeroExploration {
  readonly kind: 'muzero';
  readonly cInit: number;
  readonly cBase: number;
}

export type ExplorationSchedule = ConstantExploration | MuZeroExploration;

// MuZero's constants; MuZero uses them with Q in [0, 1], here Q is in [−1, 1]
export const MUZERO_EXPLORATION: MuZeroExploration = Object.freeze({
  kind: 'muzero',
  cInit: 1.25,
  cBase: 19652,
});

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
  // log1p avoids cancellation when n + 1 is tiny next to c_base; the fallback covers a c_base so small the ratio overflows
  const growth = Number.isFinite(ratio) ? Math.log1p(ratio) : Math.log(parentVisits + 1) - Math.log(schedule.cBase);
  const coefficient = schedule.cInit + growth;
  if (!Number.isFinite(coefficient)) {
    throw new SearchError('non-finite-result', `Exploration coefficient is not finite for n = ${parentVisits}`);
  }
  return coefficient;
}

// A nonpositive coefficient would remove or invert the prior bonus, and a nonpositive c_base breaks the logarithm
export function assertExplorationSchedule(schedule: unknown): asserts schedule is ExplorationSchedule {
  if (typeof schedule !== 'object' || schedule === null) {
    throw new SearchError('invalid-exploration', `Exploration schedule must be an object, received ${String(schedule)}`);
  }
  const raw = schedule as { kind?: unknown; cPuct?: unknown; cInit?: unknown; cBase?: unknown };
  if (raw.kind === 'constant') {
    assertPositive(raw.cPuct, 'c_puct');
    return;
  }
  if (raw.kind === 'muzero') {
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
