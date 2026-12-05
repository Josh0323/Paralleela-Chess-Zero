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
export const MUZERO_EXPLORATION: MuZeroExploration = Object.freeze({ kind: 'muzero', cInit: 1.25, cBase: 19652 });

export function explorationCoefficient(schedule: ExplorationSchedule, parentVisits: number): number {
  return schedule.kind === 'constant' ? schedule.cPuct : schedule.cInit + Math.log1p((parentVisits + 1) / schedule.cBase);
}

export function assertExploration(schedule: ExplorationSchedule): void {
  const positive = (x: number) => x > 0 && Number.isFinite(x);
  const valid = schedule.kind === 'constant' ? positive(schedule.cPuct) : schedule.kind === 'muzero' && positive(schedule.cInit) && positive(schedule.cBase);
  if (!valid) throw new Error(`Invalid exploration schedule ${JSON.stringify(schedule)}`);
}
