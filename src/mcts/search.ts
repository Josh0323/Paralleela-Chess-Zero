import type { Search, SearchParams } from '../engine/contract.js';
import { treeSearch, type SearchTree } from '../engine/search.js';
import { BatchedMcts } from './batched.js';
import { MctsError } from './errors.js';
import { SerialMcts } from './serial.js';

export function createSerialPuctSearch(): Search {
  return treeSearch(async (root, params, evaluator) => {
    const mcts = await SerialMcts.create(root, evaluator, { puct: puctOptions(params) });
    return puctTree(mcts, params.nodes, () => mcts.runSimulation());
  });
}

// The last batch is cut so nodes still equals params.nodes
export function createBatchedPuctSearch(batchSize: number): Search {
  if (!Number.isSafeInteger(batchSize) || batchSize < 1) {
    throw new MctsError('invalid-options', `batchSize must be a safe integer ≥ 1, received ${String(batchSize)}`);
  }
  return treeSearch(async (root, params, evaluator) => {
    const mcts = await BatchedMcts.create(root, evaluator, { puct: puctOptions(params), batchSize });
    return puctTree(mcts, params.nodes, () => mcts.runBatch(params.nodes - mcts.simulations));
  });
}

const puctOptions = (params: SearchParams) => ({ exploration: params.exploration, unvisitedValue: params.unvisitedValue });

function puctTree(mcts: SerialMcts | BatchedMcts, budget: number, step: () => Promise<unknown>): SearchTree {
  return {
    get nodes() {
      return mcts.simulations;
    },
    get done() {
      return mcts.simulations >= budget;
    },
    step: async () => void (await step()),
    root: () => ({
      wdl: mcts.rootWdl(),
      children: mcts.rootStatistics().map((e) => ({ move: e.action, visits: e.visits, q: e.q, prior: e.prior })),
    }),
  };
}
