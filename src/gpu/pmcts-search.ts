import type { Search } from '../engine/contract.js';
import type { GameState } from '../engine/game.js';
import { treeSearch } from '../engine/search.js';
import { PMCTS_PARTICLES } from '../pmcts/config.js';
import { pmctsIterations, pmctsTree } from '../pmcts/search.js';
import type { GpuDeviceLike } from './device.js';
import { GpuPmctsKernels, type GpuPmctsGame } from './pmcts/kernels.js';
import { GpuPmcts, type GpuPmctsNetwork } from './pmcts/search.js';

/** A network on the GPU that GpuPmcts can feed directly, and the device it runs on */
export interface ResidentNetwork {
  readonly device: GpuDeviceLike;
  readonly network: GpuPmctsNetwork;
  /** The evaluator's policy temperature for this model */
  readonly policyTemperature: number;
}

const kernelCache = new WeakMap<object, Map<object, Promise<GpuPmctsKernels<GameState>>>>();
function kernelsFor<S extends GameState>(device: GpuDeviceLike, game: GpuPmctsGame<S>): Promise<GpuPmctsKernels<S>> {
  let games = kernelCache.get(device);
  if (games === undefined) {
    games = new Map();
    kernelCache.set(device, games);
  }
  let kernels = games.get(game) as Promise<GpuPmctsKernels<S>> | undefined;
  if (kernels === undefined) {
    const cached = games;
    kernels = GpuPmctsKernels.create(device, game);
    kernels.catch(() => cached.delete(game));
    cached.set(game, kernels);
  }
  return kernels;
}

// Every step runs on the GPU; the evaluator argument is unused, since the network is fed on the GPU
export function createGpuPmctsSearch<S extends GameState>(game: GpuPmctsGame<S>, resident: ResidentNetwork, particles = PMCTS_PARTICLES): Search<S> {
  return treeSearch<S>(async (root, params) => {
    const iterations = pmctsIterations(params.nodes, particles);
    const options = { particles, iterations, seed: params.seed, policyTemperature: resident.policyTemperature };
    return pmctsTree(await GpuPmcts.create(await kernelsFor(resident.device, game), root, resident.network, options), iterations, particles);
  });
}
