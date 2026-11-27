/**
 * Real search trees for the descent tests: BatchedMcts trees grown with the synthetic evaluator, read through batchedTreeAccess
 *
 * The frozen copies have exactly the SearchNode shape (kind, state, edges with stats and child), which is all the mirror reads
 */

import type { ChessState, PuctOptions } from '../../src/index.js';
import { BatchedMcts, batchedTreeAccess } from '../../src/mcts/batched.js';
import type { ExpandedNode } from '../../src/mcts/node.js';
import { syntheticEvaluator } from './timing-evaluator.js';

export async function grownTree(root: ChessState, puct: PuctOptions, simulations: number, batchSize = 1): Promise<ExpandedNode> {
  const search = await BatchedMcts.create(root, syntheticEvaluator(), { puct, batchSize });
  while (search.simulations < simulations) await search.runBatch(simulations - search.simulations);
  const tree = batchedTreeAccess(search).root;
  if (tree.kind !== 'expanded') throw new Error('The root is terminal');
  return tree as unknown as ExpandedNode;
}
