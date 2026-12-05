import { createBatchedPuctSearch, createSerialPuctSearch, policySearch, type Search } from '../../src/index.js';
import { createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import { createCpuPmctsSearch } from '../../src/pmcts/search.js';
import { BATCH_SIZE, type SearchMode } from '../models';
import type { EngineEvaluator } from './registry';

// PMCTS runs entirely on the GPU when the custom kernels hold the network on a device it can share; otherwise on the CPU
const cpuPmcts = createCpuPmctsSearch();
const pmctsSearch: Search = (start, params, evaluator, options) => {
  const resident = (evaluator as EngineEvaluator).resident;
  return (resident ? createGpuPmctsSearch(resident) : cpuPmcts)(start, params, evaluator, options);
};

export const modelSearches: Record<SearchMode, Search> = {
  tree: createSerialPuctSearch(),
  // Up to BATCH_SIZE leaves per network call, with virtual loss
  batched: createBatchedPuctSearch(BATCH_SIZE),
  pmcts: pmctsSearch,
  policy: policySearch,
};
