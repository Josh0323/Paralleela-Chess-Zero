/**
 * The particle selector interface and its CPU implementation (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §2 step 2, §5, §7)
 *
 * A selector sees only the flat integer encoding, the iteration, N, D and the RNG key. Its output is fully determined by them,
 * so the CPU and GPU selectors must return identical paths. Particles are independent: each one's path depends only on its own
 * draws and the read-only snapshot (PMCTS v4 §3.1)
 */

import { END_LEAF, END_TERMINAL, KIND_EXPANDED, NO_CHILD } from './config.js';
import { PmctsError } from './errors.js';
import { assertCounterRange, drawCounter, drawU, sampleEdge } from './thresholds.js';
import { NODE_WORDS, type FlatTree } from './tree.js';

export interface SelectionRequest {
  readonly tree: FlatTree;
  /** Nodes changed since the previous request, ascending (for incremental GPU upload); all nodes on the first request */
  readonly dirty: readonly number[];
  /** 0-based iteration i */
  readonly iteration: number;
  readonly particles: number;
  readonly maxDepth: number;
  /** hash32(seed) */
  readonly key: number;
}

export interface SelectionResult {
  /** N·D edge slots; particle n's path is paths[n·D … n·D + lengths[n]); every other entry is 0 */
  readonly paths: Uint32Array;
  readonly lengths: Uint32Array;
  /** END_LEAF (final edge has no child) or END_TERMINAL (final edge leads to a terminal node) */
  readonly ends: Uint32Array;
}

export interface ParticleSelector {
  readonly name: string;
  select(request: SelectionRequest): Promise<SelectionResult>;
}

/** The reference selector: the same integer algorithm as the WGSL kernel, in plain loops */
export function selectOnCpu(request: SelectionRequest): SelectionResult {
  const { tree, iteration, particles, maxDepth, key } = request;
  assertCounterRange(iteration, particles, maxDepth);
  const paths = new Uint32Array(particles * maxDepth);
  const lengths = new Uint32Array(particles);
  const ends = new Uint32Array(particles);
  for (let n = 0; n < particles; n++) {
    let node = 0;
    for (let t = 0; ; t++) {
      if (node >= tree.nodeCount) throw new PmctsError('invalid-selection', `Particle ${n} reached node ${node} of ${tree.nodeCount}`);
      const base = node * NODE_WORDS;
      const edgeStart = tree.nodes[base]!;
      const edgeCount = tree.nodes[base + 1]!;
      if (tree.nodes[base + 2] !== KIND_EXPANDED || edgeCount === 0) {
        throw new PmctsError('invalid-selection', `Particle ${n} is at node ${node}, which has no edges`);
      }
      if (t >= maxDepth) throw new PmctsError('depth-overflow', `Particle ${n} needs more than D = ${maxDepth} steps`);
      const u = drawU(key, drawCounter(iteration, particles, maxDepth, n, t));
      const slot = edgeStart + sampleEdge(tree.thresh, edgeStart, edgeCount, u);
      paths[n * maxDepth + t] = slot;
      const child = tree.child[slot]!;
      if (child === NO_CHILD) {
        lengths[n] = t + 1;
        ends[n] = END_LEAF;
        break;
      }
      if (child >= tree.nodeCount) throw new PmctsError('invalid-selection', `Slot ${slot} points to node ${child}`);
      if (tree.nodes[child * NODE_WORDS + 2] !== KIND_EXPANDED) {
        lengths[n] = t + 1;
        ends[n] = END_TERMINAL;
        break;
      }
      node = child;
    }
  }
  return { paths, lengths, ends };
}

export const cpuSelector: ParticleSelector = Object.freeze({
  name: 'cpu',
  select: async (request: SelectionRequest) => selectOnCpu(request),
});
