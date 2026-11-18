// Public surface of the serial chess-aware MCTS core and its engine-contract adapter
// Internal node types, the evaluation reader, and the tree checker's checkTree are deliberately not exported
// The engine contract's Evaluator, Evaluation, and Wdl are reused, so no evaluator type is defined here
export { MctsError, type MctsErrorCode } from './errors.js';
export { SerialMcts, type MctsOptions, type SimulationTrace } from './serial.js';
export { BatchedMcts, type BatchedMctsOptions, type BatchTrace } from './batched.js';
export type { RootEdgeStatistics, TreeView, TreeViewEdge } from './report.js';
export { assertTreeInvariants } from './invariants.js';
export { createBatchedPuctSearch, createSerialPuctSearch } from './search.js';
