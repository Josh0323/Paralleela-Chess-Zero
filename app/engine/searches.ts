import { ChessState, compareMoveIds, createBatchedPuctSearch, createSerialPuctSearch, type Search } from '../../src/index.js';
import { BATCH_SIZE, type SearchMode } from '../models';

// Plays the highest-prior move from a single network evaluation of the root, with no tree search
// Reports every legal move unvisited, in prior order, so the info panel shows the raw policy
const policySearch: Search = async (start, params, evaluator) => {
  const root = ChessState.fromSnapshot(start);
  if (root.status().kind !== 'ongoing') throw new Error(`Cannot search a finished game (${root.fen()})`);
  const [evaluation] = await evaluator.evaluate([root]);
  const children = [...evaluation!.priors]
    .map(([move, prior]) => ({ move, visits: 0, q: params.unvisitedValue, prior }))
    .sort((a, b) => b.prior - a.prior || compareMoveIds(a.move, b.move));
  return {
    move: children[0]!.move,
    rootWdl: evaluation!.wdl,
    nodes: 0,
    children,
    stopReason: children.length === 1 ? 'only-move' : 'budget',
  };
};

export const modelSearches: Record<SearchMode, Search> = {
  // Serial CPU PUCT: one network evaluation per simulation, so each call runs at batch 1
  tree: createSerialPuctSearch(),
  // Virtual-loss PUCT: up to BATCH_SIZE leaves per network call
  batched: createBatchedPuctSearch(BATCH_SIZE),
  policy: policySearch,
};
