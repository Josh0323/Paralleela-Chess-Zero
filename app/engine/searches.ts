import { puctSearch, type Search } from '../../src/index.js';
import { createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import { createCpuPmctsSearch } from '../../src/pmcts/search.js';
import type { SearchMode } from '../models';
import type { EngineEvaluator } from './registry';

// PMCTS runs entirely on the GPU when the custom kernels hold the network on a device it can share; otherwise on the CPU
const cpuPmcts = createCpuPmctsSearch();
const pmctsSearch: Search = (start, params, evaluator, options) => {
  const resident = (evaluator as EngineEvaluator).resident;
  return (resident ? createGpuPmctsSearch(resident) : cpuPmcts)(start, params, evaluator, options);
};

export const modelSearches: Record<SearchMode, Search> = {
  // params.batchSize picks serial PUCT (1, or omitted) vs batched with virtual loss
  mcts: puctSearch,
  pmcts: pmctsSearch,
};
