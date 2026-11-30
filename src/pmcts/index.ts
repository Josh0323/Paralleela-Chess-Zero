// Phase B particle search (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md); internal, not re-exported from src/index.ts
export { PmctsError, type PmctsErrorCode } from './errors.js';
export * from './config.js';
export { logSoftmax, logSumExp, mixedValue, nodePolicy, type ChildStats, type NodePolicy, type NodePolicyInput } from './policy.js';
export { assertCounterRange, drawCounter, drawU, quantizeProposal, sampleEdge, type QuantizedProposal } from './thresholds.js';
export { FlatTree, NODE_WORDS, type PmctsNode } from './tree.js';
export { deduplicate, nodeBackups, updatedStatistics, type BackupTrajectory, type MergedParticle, type NodeBackup, type WeightedParticle } from './backup.js';
export { cpuSelector, selectOnCpu, type ParticleSelector, type SelectionRequest, type SelectionResult } from './select-cpu.js';
export {
  ParticleMcts,
  particleCapacity,
  type IterationTrace,
  type ParticleCapacity,
  type ParticleMctsOptions,
  type ParticleRecord,
  type PmctsNodeView,
  type PmctsRootChild,
  type PmctsRootOutput,
} from './particle.js';
export { assertIterationTrace, assertParticleTree } from './invariants.js';
