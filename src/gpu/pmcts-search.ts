// The engine contract's Search over PMCTS v4: GpuPmcts with every step on the GPU, or ParticleMcts on the CPU with any evaluator
// params.nodes becomes ceil(nodes / particles) iterations of `particles` trajectories; nodes reports the trajectories run
// It yields and checks the abort flag before each iteration, like the PUCT searches before each step

import { compareMoveIds } from '../chess/move.js';
import { ChessState } from '../chess/state.js';
import type { Evaluator, RootChild, Search, SearchParams, SearchResult } from '../engine/contract.js';
import { MctsError } from '../mcts/errors.js';
import { ParticleMcts, type PmctsRootOutput } from '../pmcts/particle.js';
import { GpuChessRules } from './chess/rules.js';
import type { GpuDeviceLike } from './device.js';
import { GpuPmctsKernels } from './pmcts/kernels.js';
import { GpuPmcts, type GpuPmctsNetwork } from './pmcts/search.js';

/** Particles per iteration, i.e. positions per network call; the dev pages and benchmarks use 16 */
export const PMCTS_PARTICLES = 16;
const SEED = 565;
const MAX_DEPTH = 64;

interface PmctsTree {
  runIteration(): Promise<unknown>;
  rootOutput(): PmctsRootOutput | Promise<PmctsRootOutput>;
  dispose?(): void;
}

/** A network on the GPU that GpuPmcts can feed directly, and the device it runs on */
export interface ResidentNetwork {
  readonly device: GpuDeviceLike;
  readonly network: GpuPmctsNetwork;
  /** Lc0Evaluator's policyTemperature for this model */
  readonly policyTemperature: number;
}

// Compiled once per device: the chess rules and PMCTS pipelines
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

/** GpuPmcts on the resident network; the evaluator argument is unused, since the network is fed on the GPU */
export function createGpuPmctsSearch(resident: ResidentNetwork, particles = PMCTS_PARTICLES): Search {
  return pmctsSearch(particles, async (root, iterations) =>
    GpuPmcts.create(await kernelsFor(resident.device), root, resident.network, {
      particles,
      iterations,
      seed: SEED,
      maxDepth: MAX_DEPTH,
      policyTemperature: resident.policyTemperature,
    }),
  );
}

/** ParticleMcts on the CPU, evaluating through the given evaluator */
export function createCpuPmctsSearch(particles = PMCTS_PARTICLES): Search {
  return pmctsSearch(particles, (root, iterations, evaluator) =>
    ParticleMcts.create(root, evaluator, { particles, iterations, seed: SEED, maxDepth: MAX_DEPTH }),
  );
}

function pmctsSearch(particles: number, create: (root: ChessState, iterations: number, evaluator: Evaluator) => Promise<PmctsTree>): Search {
  return async (start, params, evaluator, options = {}) => {
    validateParams(params);
    const root = ChessState.fromSnapshot(start);
    if (root.status().kind !== 'ongoing') throw new MctsError('terminal-root', `Cannot search a finished game (${root.fen()})`);
    const legal = root.legalMoveIds();
    // A single legal move needs no search, as in the PUCT searches; the network is never called
    if (legal.length === 1) {
      return Object.freeze({ move: legal[0]!, rootWdl: null, nodes: 0, children: Object.freeze([{ move: legal[0]!, visits: 0, q: params.unvisitedValue, prior: 1 }]), stopReason: 'only-move' });
    }
    const iterations = Math.ceil(params.nodes / particles);
    const tree = await create(root, iterations, evaluator);
    try {
      let done = 0;
      while (done < iterations) {
        await options.yieldNow?.();
        if (options.signal?.aborted) break;
        await tree.runIteration();
        done++;
      }
      const output = await tree.rootOutput();
      return report(output, params, done * particles, done === iterations ? 'budget' : 'aborted');
    } finally {
      tree.dispose?.();
    }
  };
}

function validateParams(params: SearchParams): void {
  if (!Number.isSafeInteger(params.nodes) || params.nodes < 1) {
    throw new MctsError('invalid-budget', `nodes must be a safe integer ≥ 1, received ${String(params.nodes)}`);
  }
}

// children in the PUCT searches' order: most visits, then larger prior, then smaller MoveId; move is PMCTS's own choice (argmax π̄)
// PMCTS keeps no root WDL, only the root's scalar value, so rootWdl is null
function report(output: PmctsRootOutput, params: SearchParams, nodes: number, stopReason: SearchResult['stopReason']): SearchResult {
  const children: RootChild[] = [...output.children]
    .sort((a, b) => b.visits - a.visits || b.prior - a.prior || compareMoveIds(a.move, b.move))
    .map((c) => Object.freeze({ move: c.move, visits: c.visits, q: c.q ?? params.unvisitedValue, prior: c.prior }));
  return Object.freeze({ move: output.move, rootWdl: null, nodes, children: Object.freeze(children), stopReason });
}
