// PMCTS v4 Algorithm 2 with every step on the GPU (pmcts.wgsl): the host queues each iteration and reads back only what it
// reports. ParticleMcts (src/pmcts/particle.ts) is the float64 reference: same tree, node order and draws, values in float32

import { legalMoveKeys, makeMove } from '../../chess/mailbox/movegen.js';
import { positionFromFen, type Position } from '../../chess/mailbox/position.js';
import { moveIdOf, moveKeyOf, type ChessState } from '../../chess/state.js';
import type { Search } from '../../engine/contract.js';
import { LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { hash32 } from '../../engine/rng.js';
import { treeSearch } from '../../engine/search.js';
import { PMCTS_C_SCALE, PMCTS_C_VISIT, PMCTS_ETA, PMCTS_MAX_DEPTH, PMCTS_PARTICLES, RESCALE_EPSILON, THRESHOLD_RESOLUTION } from '../../pmcts/config.js';
import { pmctsRootOutput, type PmctsNodeView, type PmctsRootOutput } from '../../pmcts/particle.js';
import { pmctsIterations, pmctsTree } from '../../pmcts/search.js';
import { assertCounterRange } from '../../pmcts/thresholds.js';
import {
  BUFFER_USAGE,
  compileKernels,
  createBuffer,
  f32Bits,
  readBuffers,
  upload,
  withErrorScopes,
  type GpuBufferLike,
  type GpuComputePipelineLike,
  type GpuDeviceLike,
} from '../device.js';
import { FIELD, MAX_MOVES, MOVE_LIST_WORDS, NONE, POSITION_WORDS, packPosition } from '../chess/layout.js';
import { LC0_BINDINGS, LC0_CONSTANTS, LC0_WGSL, lc0PolicyTable } from '../chess/lc0.js';
import { RULES_BINDINGS, RULES_WORKGROUP_SIZE } from '../chess/rules.js';
import pmctsWgsl from './pmcts.wgsl?raw';

export interface GpuPmctsNetwork {
  /** Runs on batch positions' planes, written by encode_planes, already on the GPU; the policy logits and WDL stay on the GPU */
  run(planes: GpuBufferLike, batch: number): Promise<NetworkOutput>;
  dispose?(): void;
}

interface NetworkOutput {
  readonly policy: GpuBufferLike;
  readonly wdl: GpuBufferLike;
}

export interface GpuPmctsOptions {
  /** N, at most PMCTS_PARTICLE_LIMIT */
  readonly particles: number;
  /** M; the tree holds N·M + 1 nodes */
  readonly iterations: number;
  readonly seed: number;
  /** The evaluator's policy temperature (Lc0Evaluator's policyTemperature) */
  readonly policyTemperature?: number;
}

/** A network on the GPU that GpuPmcts can feed directly, and the device it runs on */
export interface ResidentNetwork {
  readonly device: GpuDeviceLike;
  readonly network: GpuPmctsNetwork;
  /** The evaluator's policy temperature for this model */
  readonly policyTemperature: number;
}

/** Expansion and backup run as one workgroup of this many invocations, one per particle */
export const PMCTS_PARTICLE_LIMIT = 256;

// pmcts.wgsl's structs, in u32 words
const NODE = Object.freeze({ edgeCount: 0, terminal: 1, raw: 2, v: 3, m: 4, words: 5 });
const EDGE = Object.freeze({ key: 0, child: 1, threshold: 2, prior: 3, logTarget: 4, words: 5 });
const SEARCH = Object.freeze({ nodeCount: 0, firstNew: 1, newCount: 2, evalCount: 3, error: 4, words: 5 });
const ROOT_CHILD = Object.freeze({ visits: 0, q: 1, words: 2 });
const PARTICLE_WORDS = 5 + PMCTS_MAX_DEPTH + 1;
const ERRORS = Object.freeze({ selection: 1, nodeCapacity: 2 });

/** Stands for log 0 (−∞), which WGSL has no portable value for */
const LOG_ZERO = -3e38;
const BINDINGS = Object.freeze({ pmcts: 12, nodes: 13, edges: 14, particles: 15, search: 16, wdl: 17, rootChildren: 18 });

const KERNELS = ['select_paths', 'expand', 'encode_planes', 'evaluate', 'backup'] as const;
type Kernel = (typeof KERNELS)[number];

interface Kernels {
  readonly pipelines: Readonly<Record<Kernel, GpuComputePipelineLike>>;
  readonly policyTable: GpuBufferLike;
}

// Compiled once per device, with the lc0 policy table they read
const kernelCache = new WeakMap<GpuDeviceLike, Promise<Kernels>>();

function kernelsFor(device: GpuDeviceLike): Promise<Kernels> {
  let kernels = kernelCache.get(device);
  if (kernels === undefined) {
    kernels = compile(device);
    kernels.catch(() => kernelCache.delete(device));
    kernelCache.set(device, kernels);
  }
  return kernels;
}

async function compile(device: GpuDeviceLike): Promise<Kernels> {
  // A particle's path is a fixed-size array, so its length must be a WGSL constant rather than an override
  const code = `const MAX_DEPTH: u32 = ${PMCTS_MAX_DEPTH}u;\n${LC0_WGSL}${pmctsWgsl}`;
  const constants = {
    ...LC0_CONSTANTS,
    PARTICLE_LIMIT: PMCTS_PARTICLE_LIMIT,
    R: THRESHOLD_RESOLUTION,
    LOG_ZERO,
    ETA: PMCTS_ETA,
    C_VISIT: PMCTS_C_VISIT,
    C_SCALE: PMCTS_C_SCALE,
    RESCALE_EPSILON,
  };
  const pipelines = await compileKernels(device, code, 'pcz-pmcts', KERNELS, constants);
  return { pipelines, policyTable: upload(device, new Uint32Array(lc0PolicyTable().buffer), 'pcz-pmcts-policy-table') };
}

// The root at node 0, with its game history after the tree, so that repetitions and the network's history planes see it
function packRoot(root: ChessState, nodeCapacity: number): { readonly positions: Uint32Array; readonly keys: readonly number[] } {
  const chain: Position[] = [positionFromFen(root.startFen)];
  const moves: number[] = [NONE];
  for (const id of root.history()) {
    moves.push(moveKeyOf(id));
    chain.push(makeMove(chain.at(-1)!, moves.at(-1)!));
  }
  const positions = new Uint32Array((nodeCapacity + chain.length - 1) * POSITION_WORDS);
  packPosition(chain.at(-1)!, positions, 0, chain.length > 1 ? nodeCapacity + chain.length - 2 : NONE, moves.at(-1)!);
  for (let k = 0; k < chain.length - 1; k++) {
    packPosition(chain[k]!, positions, (nodeCapacity + k) * POSITION_WORDS, k === 0 ? NONE : nodeCapacity + k - 1, moves[k]!);
  }
  return { positions, keys: legalMoveKeys(chain.at(-1)!) };
}

function checkErrors(search: Uint32Array): void {
  const errors = search[SEARCH.error]!;
  if (errors === 0) return;
  const names = Object.entries(ERRORS).filter(([, bit]) => (errors & bit) !== 0).map(([name]) => name);
  throw new Error(`The GPU search stopped with errors: ${names.join(', ')}`);
}

const floats = (words: Uint32Array): Float32Array => new Float32Array(words.buffer, words.byteOffset, words.length);

export class GpuPmcts {
  readonly particles: number;
  readonly iterationBudget: number;
  readonly nodeCapacity: number;
  readonly #device: GpuDeviceLike;
  readonly #network: GpuPmctsNetwork;
  readonly #kernels: Kernels;
  readonly #owned: readonly GpuBufferLike[];
  readonly #pmcts: GpuBufferLike;
  readonly #planes: GpuBufferLike;
  readonly #nodes: GpuBufferLike;
  readonly #edges: GpuBufferLike;
  readonly #positions: GpuBufferLike;
  readonly #targets: GpuBufferLike;
  readonly #search: GpuBufferLike;
  readonly #rootChildren: GpuBufferLike;
  readonly #groups: Partial<Record<Kernel, unknown>>;
  readonly #workgroups: Readonly<Record<Kernel, number>>;
  #output: NetworkOutput | null = null;
  #previous: Promise<void> = Promise.resolve();
  #iteration = 0;

  private constructor(device: GpuDeviceLike, network: GpuPmctsNetwork, kernels: Kernels, root: ChessState, options: Required<GpuPmctsOptions>, owned: GpuBufferLike[]) {
    const N = options.particles;
    this.particles = N;
    this.iterationBudget = options.iterations;
    this.nodeCapacity = N * options.iterations + 1;
    this.#device = device;
    this.#network = network;
    this.#kernels = kernels;
    this.#owned = owned;

    const buffer = (words: number, label: string, initial?: Uint32Array, usage?: number): GpuBufferLike => {
      const created = createBuffer(device, words * 4, label, usage);
      owned.push(created);
      if (initial !== undefined) device.queue.writeBuffer(created, 0, new Uint8Array(initial.buffer, initial.byteOffset, initial.byteLength));
      return created;
    };
    const uniform = BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST;
    const { positions, keys } = packRoot(root, this.nodeCapacity);
    const rootEdges = new Uint32Array(keys.length * EDGE.words);
    keys.forEach((key, a) => rootEdges.set([key, NONE], a * EDGE.words));
    const key = hash32(options.seed >>> 0);

    this.#pmcts = buffer(8, 'pcz-pmcts-params', Uint32Array.of(N, 0, key, this.nodeCapacity, f32Bits(options.policyTemperature)), uniform);
    // The rules' Params: N positions, move keys written into MOVE_LIST_WORDS-word lists
    const rules = buffer(4, 'pcz-pmcts-rules-params', Uint32Array.of(N, 1, MOVE_LIST_WORDS, 0), uniform);
    this.#positions = buffer(positions.length, 'pcz-pmcts-positions', positions);
    const moves = buffer(N * MOVE_LIST_WORDS, 'pcz-pmcts-moves');
    const children = buffer(N * POSITION_WORDS, 'pcz-pmcts-children');
    this.#targets = buffer(N, 'pcz-pmcts-targets');
    this.#planes = buffer(N * LC0_INPUT_SIZE, 'pcz-pmcts-planes');
    this.#nodes = buffer(this.nodeCapacity * NODE.words, 'pcz-pmcts-nodes', Uint32Array.of(keys.length));
    this.#edges = buffer(this.nodeCapacity * MAX_MOVES * EDGE.words, 'pcz-pmcts-edges', rootEdges);
    const particles = buffer(N * PARTICLE_WORDS, 'pcz-pmcts-particles');
    // The root is the one new node, and the one evaluation
    this.#search = buffer(SEARCH.words, 'pcz-pmcts-search', Uint32Array.of(1, 0, 1, 1, 0));
    this.#rootChildren = buffer(MAX_MOVES * ROOT_CHILD.words, 'pcz-pmcts-root-children');

    const tree = [
      [BINDINGS.pmcts, this.#pmcts],
      [BINDINGS.nodes, this.#nodes],
      [BINDINGS.edges, this.#edges],
      [BINDINGS.search, this.#search],
    ] as const;
    // With 'auto' layouts each kernel binds exactly what its code uses; evaluate's group follows the network's outputs
    this.#groups = {
      select_paths: this.#bindGroup('select_paths', [...tree, [BINDINGS.particles, particles]]),
      expand: this.#bindGroup('expand', [
        ...tree,
        [BINDINGS.particles, particles],
        [RULES_BINDINGS.positions, this.#positions],
        [RULES_BINDINGS.moves, moves],
        [RULES_BINDINGS.params, rules],
        [RULES_BINDINGS.children, children],
        [LC0_BINDINGS.targets, this.#targets],
      ]),
      encode_planes: this.#bindGroup('encode_planes', [
        [RULES_BINDINGS.positions, this.#positions],
        [RULES_BINDINGS.params, rules],
        [LC0_BINDINGS.planes, this.#planes],
        [LC0_BINDINGS.targets, this.#targets],
      ]),
      backup: this.#bindGroup('backup', [...tree, [BINDINGS.particles, particles], [BINDINGS.rootChildren, this.#rootChildren]]),
    };
    const perParticle = Math.ceil(N / RULES_WORKGROUP_SIZE);
    // encode_planes runs one invocation per history step
    this.#workgroups = { select_paths: perParticle, expand: 1, encode_planes: Math.ceil((8 * N) / RULES_WORKGROUP_SIZE), evaluate: perParticle, backup: 1 };
  }

  // Uploads the root and its game history, then evaluates it alone (Alg. 2 step 2); backup then sees no particles and only
  // gives the root its first thresholds
  static async create(device: GpuDeviceLike, root: ChessState, network: GpuPmctsNetwork, options: GpuPmctsOptions): Promise<GpuPmcts> {
    const resolved: Required<GpuPmctsOptions> = { policyTemperature: 1, ...options };
    const { particles, iterations, seed } = resolved;
    if (!Number.isSafeInteger(particles) || particles < 1 || particles > PMCTS_PARTICLE_LIMIT) {
      throw new Error(`particles must be 1 to ${PMCTS_PARTICLE_LIMIT}, received ${String(particles)}`);
    }
    if (!Number.isSafeInteger(iterations) || iterations < 1) throw new Error(`iterations must be a safe integer ≥ 1, received ${String(iterations)}`);
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) throw new Error(`seed must be a u32, received ${String(seed)}`);
    assertCounterRange(iterations - 1, particles, PMCTS_MAX_DEPTH);
    if (root.status().kind !== 'ongoing') throw new Error(`Cannot search a finished game (${root})`);

    const kernels = await kernelsFor(device);
    const owned: GpuBufferLike[] = [];
    try {
      const search = await withErrorScopes(device, 'GPU PMCTS setup', () => {
        const created = new GpuPmcts(device, network, kernels, root, resolved, owned);
        created.#submit(['encode_planes']);
        return created;
      });
      const output = await network.run(search.#planes, 1);
      await withErrorScopes(device, 'GPU PMCTS root evaluation', () => {
        search.#bindOutput(output);
        search.#submit(['evaluate', 'backup']);
      });
      return search;
    } catch (error) {
      for (const buffer of owned) buffer.destroy();
      throw error;
    }
  }

  async runIteration(): Promise<void> {
    if (this.#iteration >= this.iterationBudget) {
      throw new Error(`All ${this.iterationBudget} iterations of the tree's capacity have run`);
    }
    const queue = this.#device.queue;
    queue.writeBuffer(this.#pmcts, 4, new Uint8Array(Uint32Array.of(this.#iteration).buffer));
    this.#submit(['select_paths', 'expand', 'encode_planes']);
    this.#bindOutput(await this.#network.run(this.#planes, this.particles));
    this.#submit(['evaluate', 'backup']);
    // At most one iteration stays in flight: the GPU always has the next one queued, and the time limit and abort, checked
    // between iterations, overshoot by at most one
    const done = queue.onSubmittedWorkDone();
    await this.#previous;
    this.#previous = done;
    this.#iteration++;
  }

  /** The tree in ParticleMcts.describe()'s form; this is a readback */
  async describe(): Promise<readonly PmctsNodeView[]> {
    const [search] = await readBuffers(this.#device, [[this.#search, SEARCH.words]]);
    checkErrors(search);
    const count = search[SEARCH.nodeCount]!;
    const [nodes, positions, edges] = await readBuffers(this.#device, [
      [this.#nodes, count * NODE.words],
      [this.#positions, count * POSITION_WORDS],
      [this.#edges, count * MAX_MOVES * EDGE.words],
    ]);
    const values = floats(nodes);
    return Array.from({ length: count }, (_, i): PmctsNodeView => {
      const node = i * NODE.words;
      const children = Array.from({ length: nodes[node + NODE.edgeCount]! }, (_, a) => {
        const child = edges[(i * MAX_MOVES + a) * EDGE.words + EDGE.child]!;
        return child === NONE ? -1 : child;
      });
      return Object.freeze({
        index: i,
        parent: i === 0 ? -1 : positions[i * POSITION_WORDS + FIELD.parent]!,
        action: i === 0 ? null : moveIdOf(positions[i * POSITION_WORDS + FIELD.move]!),
        kind: nodes[node + NODE.terminal] === 0 ? 'expanded' : 'terminal',
        rawValue: values[node + NODE.raw]!,
        v: values[node + NODE.v]!,
        M: values[node + NODE.m]!,
        children: Object.freeze(children),
      });
    });
  }

  /** ParticleMcts.rootOutput(), in float64 from the GPU's float32 statistics; one small readback */
  async rootOutput(): Promise<PmctsRootOutput> {
    const [search, root, edges, rootChildren] = await readBuffers(this.#device, [
      [this.#search, SEARCH.words],
      [this.#nodes, NODE.words],
      [this.#edges, MAX_MOVES * EDGE.words],
      [this.#rootChildren, MAX_MOVES * ROOT_CHILD.words],
    ]);
    checkErrors(search);
    const rootValues = floats(root);
    const edgeValues = floats(edges);
    const childValues = floats(rootChildren);
    const count = root[NODE.edgeCount]!;
    const moves = Array.from({ length: count }, (_, a) => moveIdOf(edges[a * EDGE.words + EDGE.key]!));
    const priors = Array.from({ length: count }, (_, a) => edgeValues[a * EDGE.words + EDGE.prior]!);
    const children = Array.from({ length: count }, (_, a) => {
      const visits = childValues[a * ROOT_CHILD.words + ROOT_CHILD.visits]!;
      return visits === 0 ? null : { q: childValues[a * ROOT_CHILD.words + ROOT_CHILD.q]!, visits };
    });
    return pmctsRootOutput(moves, priors, rootValues[NODE.raw]!, rootValues[NODE.v]!, children);
  }

  dispose(): void {
    for (const buffer of this.#owned) buffer.destroy();
  }

  #bindGroup(kernel: Kernel, entries: readonly (readonly [number, GpuBufferLike])[]): unknown {
    return this.#device.createBindGroup({
      layout: this.#kernels.pipelines[kernel].getBindGroupLayout(0),
      entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
  }

  // The network may reallocate its outputs for a larger batch
  #bindOutput(output: NetworkOutput): void {
    if (output.policy === this.#output?.policy && output.wdl === this.#output.wdl) return;
    this.#output = output;
    this.#groups.evaluate = this.#bindGroup('evaluate', [
      [BINDINGS.pmcts, this.#pmcts],
      [BINDINGS.nodes, this.#nodes],
      [BINDINGS.edges, this.#edges],
      [BINDINGS.search, this.#search],
      [RULES_BINDINGS.positions, this.#positions],
      [LC0_BINDINGS.targets, this.#targets],
      [LC0_BINDINGS.logits, output.policy],
      [LC0_BINDINGS.policyTable, this.#kernels.policyTable],
      [BINDINGS.wdl, output.wdl],
    ]);
  }

  // One compute pass; WebGPU makes each dispatch's writes visible to the next
  #submit(kernels: readonly Kernel[]): void {
    const encoder = this.#device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const kernel of kernels) {
      pass.setPipeline(this.#kernels.pipelines[kernel]);
      pass.setBindGroup(0, this.#groups[kernel]);
      pass.dispatchWorkgroups(this.#workgroups[kernel]);
    }
    pass.end();
    this.#device.queue.submit([encoder.finish()]);
  }
}

// Every step runs on the GPU; the evaluator argument is unused, since the network is fed on the GPU
export function createGpuPmctsSearch(resident: ResidentNetwork, particles = PMCTS_PARTICLES): Search<ChessState> {
  return treeSearch<ChessState>(async (root, params) => {
    const iterations = pmctsIterations(params.nodes, particles);
    const options = { particles, iterations, seed: params.seed, policyTemperature: resident.policyTemperature };
    return pmctsTree(await GpuPmcts.create(resident.device, root, resident.network, options), iterations, particles);
  });
}
