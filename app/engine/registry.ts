import { UniformEvaluator, createRandomMover, type EvaluatorFactory, type Search } from '../../src/index.js';

// TODO(Ethan): replace with the CPU PUCT search (a `Search` from src/engine/contract.ts).
// It should check options.signal.aborted and call options.yieldNow() once per simulation so the UI can stop it.
export const modelSearch: Search = createRandomMover();

// TODO(Gordon): replace with the ONNX Runtime evaluator.
// It receives the models.json entry and the downloaded bytes, already checked against the entry's sha256.
export const createEvaluator: EvaluatorFactory = async () => new UniformEvaluator();
