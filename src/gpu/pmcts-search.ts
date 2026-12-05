import type { Search } from '../engine/contract.js';
import { treeSearch } from '../engine/search.js';
import { PMCTS_MAX_DEPTH, PMCTS_PARTICLES, pmctsIterations, pmctsTree } from '../pmcts/search.js';
import { GpuChessRules } from './chess/rules.js';
import type { GpuDeviceLike } from './device.js';
import { GpuPmctsKernels } from './pmcts/kernels.js';
import { GpuPmcts, type GpuPmctsNetwork } from './pmcts/search.js';

/** A network on the GPU that GpuPmcts can feed directly, and the device it runs on */
export interface ResidentNetwork {
  readonly device: GpuDeviceLike;
  readonly network: GpuPmctsNetwork;
  /** Lc0Evaluator's policyTemperature for this model */
  readonly policyTemperature: number;
}

const kernelCache = new WeakMap<object, Promise<GpuPmctsKernels>>();
function kernelsFor(device: GpuDeviceLike): Promise<GpuPmctsKernels> {
  let kernels = kernelCache.get(device);
  if (kernels === undefined) {
    kernels = GpuChessRules.create(device).then((rules) => GpuPmctsKernels.create(rules));
    kernels.catch(() => kernelCache.delete(device));
    kernelCache.set(device, kernels);
  }
  return kernels;
}

// Every step runs on the GPU; the evaluator argument is unused, since the network is fed on the GPU
export function createGpuPmctsSearch(resident: ResidentNetwork, particles = PMCTS_PARTICLES): Search {
  return treeSearch(async (root, params) => {
    const iterations = pmctsIterations(params.nodes, particles);
    const options = { particles, iterations, seed: params.seed, maxDepth: PMCTS_MAX_DEPTH, policyTemperature: resident.policyTemperature };
    return pmctsTree(await GpuPmcts.create(await kernelsFor(resident.device), root, resident.network, options), iterations, particles);
  });
}
