import { ChessState, compareMoveIds, createBatchedPuctSearch, createSerialPuctSearch, type Search } from '../../src/index.js';
import { acquireSelectionDevice, type GpuDeviceLike, type GpuLike } from '../../src/gpu/device.js';
import { createCpuPmctsSearch, createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import { createGpuBatchedPuctSearch } from '../../src/gpu/search.js';
import { BATCH_SIZE, type SearchMode } from '../models';
import type { EngineEvaluator } from './registry';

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

// The descent kernel's device, created on the first GPU search and kept for the worker's life; a failed request is retried next time
// It is separate from ONNX Runtime's WebGPU device, so the network and the descent never share buffers
let descentDevice: Promise<GpuDeviceLike> | null = null;

function acquireDescentDevice(): Promise<GpuDeviceLike> {
  descentDevice ??= acquireSelectionDevice((navigator as Navigator & { gpu?: GpuLike }).gpu as GpuLike).then(
    ({ device }) => device,
    (error: unknown) => {
      descentDevice = null;
      throw error;
    },
  );
  return descentDevice;
}

const gpuBatchedSearch: Search = async (start, params, evaluator, options) =>
  createGpuBatchedPuctSearch(BATCH_SIZE, await acquireDescentDevice())(start, params, evaluator, options);

// PMCTS runs entirely on the GPU when the custom kernels hold the network on a device it can share; otherwise on the CPU
const cpuPmcts = createCpuPmctsSearch();
const pmctsSearch: Search = (start, params, evaluator, options) => {
  const resident = (evaluator as EngineEvaluator).resident;
  return (resident ? createGpuPmctsSearch(resident) : cpuPmcts)(start, params, evaluator, options);
};

export const modelSearches: Record<SearchMode, Search> = {
  // Serial CPU PUCT: one network evaluation per simulation, so each call runs at batch 1
  tree: createSerialPuctSearch(),
  // Virtual-loss PUCT: up to BATCH_SIZE leaves per network call
  batched: createBatchedPuctSearch(BATCH_SIZE),
  // The same search with selection, virtual loss and descent in a WebGPU compute shader; the CPU tree stays authoritative
  'gpu-batched': gpuBatchedSearch,
  pmcts: pmctsSearch,
  policy: policySearch,
};
