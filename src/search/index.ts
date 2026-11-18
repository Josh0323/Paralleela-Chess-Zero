// Public surface of the Stage 1 PUCT mathematics
// These are pure functions over immutable statistics, with no tree, traversal, evaluator, or chess heuristics
export { SearchError, type SearchErrorCode } from './errors.js';
export { PRIOR_SUM_TOLERANCE, normalizePriors, validatePriorDistribution } from './priors.js';
export { applyEdgeBackup, applyVirtualLoss, createEdgeStats, initialEdgeStats, meanActionValue, type EdgeStats } from './edge.js';
export {
  PMCTS_V4_TABLE1_PUCT,
  explorationCoefficient,
  type ConstantExploration,
  type ExplorationSchedule,
  type PmctsDynamicExploration,
} from './exploration.js';
export {
  parentVisitCount,
  scorePuctEdges,
  selectPuctAction,
  type ActionEdge,
  type PuctOptions,
  type PuctScore,
  type PuctSelection,
} from './select.js';
export { backupPath, terminalValue, valueForPlayer, type PathEdge, type PerspectiveValue } from './value.js';
