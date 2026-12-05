import { logSumExp } from './policy.js';

export interface WeightedParticle {
  readonly particle: number;
  readonly finalSlot: number;
  readonly logWeight: number;
}

// One particle per final edge, carrying log Σ w of its duplicates; the survivor is the smallest index, and output is in survivor order
export function deduplicate(particles: readonly WeightedParticle[]): WeightedParticle[] {
  const groups = new Map<number, WeightedParticle[]>();
  for (const p of particles) {
    const group = groups.get(p.finalSlot);
    if (group === undefined) groups.set(p.finalSlot, [p]);
    else group.push(p);
  }
  const out = [...groups.values()].map((group) => {
    const sorted = [...group].sort((a, b) => a.particle - b.particle);
    return { particle: sorted[0]!.particle, finalSlot: sorted[0]!.finalSlot, logWeight: logSumExp(sorted.map((p) => p.logWeight)) };
  });
  return out.sort((a, b) => a.particle - b.particle);
}

/** A surviving path: its nodes and the return at each, from that node's side to move */
export interface BackupTrajectory {
  readonly logWeight: number;
  readonly nodes: readonly number[];
  readonly returns: readonly number[];
}

export interface NodeBackup {
  readonly node: number;
  /** ν, Eq. 8 */
  readonly nu: number;
  /** 1 / Σ w̄² */
  readonly ess: number;
}

// Per node on any path, ordered by node index: the self-normalized weighted return ν and the effective sample size
export function nodeBackups(trajectories: readonly BackupTrajectory[]): NodeBackup[] {
  const through = new Map<number, { logWeight: number; ret: number }[]>();
  for (const trajectory of trajectories) {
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
      for (const e of entries) {
        const w = Math.exp(e.logWeight - z);
        nu += w * e.ret;
        sumSquares += w * w;
      }
      return { node, nu, ess: 1 / sumSquares };
    });
}

// Eq. 9: v + (ν − v)·ESS/(M + ESS) and M + ESS
export function updatedStatistics(v: number, m: number, backup: Pick<NodeBackup, 'nu' | 'ess'>): { v: number; M: number } {
  const total = m + backup.ess;
  return { v: v + ((backup.nu - v) * backup.ess) / total, M: total };
}
