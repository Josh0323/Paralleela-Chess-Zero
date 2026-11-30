/**
 * Deduplication and weighted backup (PMCTS v4 Alg. 2 steps 11–14; Eqs. 8–9; docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §2, §12.3)
 *
 * Pure functions over plain data, so each step can be checked against hand-computed values. Weights are natural-log weights in
 * float64; normalization subtracts the per-node maximum (B3)
 */

import { PmctsError } from './errors.js';
import { logSumExp } from './policy.js';

export interface WeightedParticle {
  /** Particle index n */
  readonly particle: number;
  /** Final edge slot: equal slots ⇔ equal trajectories (B3) */
  readonly finalSlot: number;
  readonly logWeight: number;
}

export interface MergedParticle extends WeightedParticle {
  /** Indices of every particle merged into this one, ascending; the first is the survivor */
  readonly members: readonly number[];
}

/**
 * Alg. 2 step 11: one particle per final edge, carrying log Σ w of its duplicates; the survivor is the smallest index
 *
 * Output is ordered by survivor index
 */
export function deduplicate(particles: readonly WeightedParticle[]): MergedParticle[] {
  const groups = new Map<number, WeightedParticle[]>();
  for (const p of particles) {
    const group = groups.get(p.finalSlot);
    if (group === undefined) groups.set(p.finalSlot, [p]);
    else group.push(p);
  }
  const out: MergedParticle[] = [];
  for (const group of groups.values()) {
    const sorted = [...group].sort((a, b) => a.particle - b.particle);
    out.push(
      Object.freeze({
        particle: sorted[0]!.particle,
        finalSlot: sorted[0]!.finalSlot,
        logWeight: logSumExp(sorted.map((p) => p.logWeight)),
        members: Object.freeze(sorted.map((p) => p.particle)),
      }),
    );
  }
  return out.sort((a, b) => a.particle - b.particle);
}

/** One surviving trajectory for the backup: the nodes s_1 … s_T and the return νⁿ(s_t) at each */
export interface BackupTrajectory {
  readonly logWeight: number;
  readonly nodes: readonly number[];
  readonly returns: readonly number[];
}

export interface NodeBackup {
  readonly node: number;
  /** Surviving particles through the node */
  readonly count: number;
  /** ν_i(s_t), Eq. 8 left */
  readonly nu: number;
  /** ESS(s_t) = 1/Σ w̄², p. 6 */
  readonly ess: number;
  /** Σ w̄ in float64 (1 up to rounding); exposed for the invariant checker */
  readonly normalizedSum: number;
}

/** Alg. 2 steps 12–13 for every node on any trajectory, ordered by node index */
export function nodeBackups(trajectories: readonly BackupTrajectory[]): NodeBackup[] {
  const through = new Map<number, { logWeight: number; ret: number }[]>();
  for (const trajectory of trajectories) {
    if (trajectory.nodes.length !== trajectory.returns.length || trajectory.nodes.length === 0) {
      throw new PmctsError('invariant-violation', 'A trajectory needs one return per node and at least the root');
    }
    if (new Set(trajectory.nodes).size !== trajectory.nodes.length) throw new PmctsError('invariant-violation', 'A trajectory repeats a node');
    if (!Number.isFinite(trajectory.logWeight)) throw new PmctsError('invariant-violation', `Non-finite log-weight ${trajectory.logWeight}`);
    trajectory.nodes.forEach((node, t) => {
      const entry = { logWeight: trajectory.logWeight, ret: trajectory.returns[t]! };
      const list = through.get(node);
      if (list === undefined) through.set(node, [entry]);
      else list.push(entry);
    });
  }
  return [...through.entries()]
    .sort(([a], [b]) => a - b)
    .map(([node, entries]) => {
      const z = logSumExp(entries.map((e) => e.logWeight));
      let nu = 0;
      let sumSquares = 0;
      let normalizedSum = 0;
      for (const e of entries) {
        const w = Math.exp(e.logWeight - z);
        nu += w * e.ret;
        sumSquares += w * w;
        normalizedSum += w;
      }
      return Object.freeze({ node, count: entries.length, nu, ess: 1 / sumSquares, normalizedSum });
    });
}

/** Alg. 2 step 14, Eq. 9: v + (ν − v)·ESS/(M + ESS) and M + ESS */
export function updatedStatistics(v: number, m: number, backup: Pick<NodeBackup, 'nu' | 'ess'>): { v: number; M: number } {
  const total = m + backup.ess;
  return { v: v + ((backup.nu - v) * backup.ess) / total, M: total };
}
