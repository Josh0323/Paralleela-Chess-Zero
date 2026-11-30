// The engine contract's Search over GpuBatchedMcts: the same search as createBatchedPuctSearch, with selection, virtual loss and
// descent in the GPU descent kernel; given the same evaluations it builds the same tree (G16, REF-1)
// The device stays the caller's; each call creates its own arena and tables and destroys them when it returns

import type { Search } from '../engine/contract.js';
import { puctSearch } from '../mcts/search.js';
import type { GpuDeviceLike } from './device.js';
import { GpuBatchedMcts } from './gpu-batched.js';

export function createGpuBatchedPuctSearch(batchSize: number, device: GpuDeviceLike): Search {
  return puctSearch(
    (root, evaluator, puct) => GpuBatchedMcts.create(root, evaluator, { puct, batchSize }, { device }),
    (mcts, remaining) => mcts.runBatch(remaining),
    (mcts) => mcts.dispose(),
  );
}
