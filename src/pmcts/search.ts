import type { Search } from '../engine/contract.js';
import { treeSearch, type SearchTree } from '../engine/search.js';
import { ParticleMcts, type PmctsRootOutput } from './particle.js';

/** Particles per iteration, i.e. positions per network call */
export const PMCTS_PARTICLES = 16;
export const PMCTS_MAX_DEPTH = 64;

interface ParticleSearch {
  runIteration(): Promise<unknown>;
  rootOutput(): PmctsRootOutput | Promise<PmctsRootOutput>;
  dispose?(): void;
}

export const pmctsIterations = (nodes: number, particles: number) => Math.ceil(nodes / particles);

// nodes counts trajectories; the move is PMCTS's own choice (argmax π̄), and PMCTS keeps no root WDL
export function pmctsTree(search: ParticleSearch, iterations: number, particles: number): SearchTree {
  let iteration = 0;
  return {
    get nodes() {
      return iteration * particles;
    },
    get done() {
      return iteration === iterations;
    },
    async step() {
      await search.runIteration();
      iteration++;
    },
    async root() {
      const output = await search.rootOutput();
      return { move: output.move, wdl: null, children: output.children };
    },
    dispose: () => search.dispose?.(),
  };
}

export function createCpuPmctsSearch(particles = PMCTS_PARTICLES): Search {
  return treeSearch(async (root, params, evaluator) => {
    const iterations = pmctsIterations(params.nodes, particles);
    const search = await ParticleMcts.create(root, evaluator, { particles, iterations, seed: params.seed, maxDepth: PMCTS_MAX_DEPTH });
    return pmctsTree(search, iterations, particles);
  });
}
