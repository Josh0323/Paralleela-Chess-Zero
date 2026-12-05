// PMCTS v4 Algorithm 2 with every step on the GPU: selection, expansion, evaluation, reweighting, deduplication, backup and
// the next thresholds. The host only queues work and reads nothing back until it asks for the tree or the move.
// ParticleMcts (src/pmcts/particle.ts) is the float64 reference: same tree, node order and draws, values in float32

import type { GameState } from '../../engine/game.js';
import { hash32 } from '../../engine/rng.js';
import { PMCTS_MAX_DEPTH } from '../../pmcts/config.js';
import { pmctsRootOutput, type PmctsNodeView, type PmctsRootOutput } from '../../pmcts/particle.js';
import { assertCounterRange } from '../../pmcts/thresholds.js';
import { createBuffer, readBuffer, type GpuBufferLike } from '../device.js';
import { NONE } from '../chess/layout.js';
import { PMCTS_PARTICLE_LIMIT, type GpuPmctsBuffers, type GpuPmctsGame, type GpuPmctsKernels } from './kernels.js';
import { BATCH, BATCH_ERROR, EDGE_DATA, EDGE_WORDS, KIND_EXPANDED, NODE_WORDS, STAT, STAT_WORDS, batchWords } from './layout.js';

export interface GpuPmctsNetwork {
  /** Runs on batch positions' planes, written by the game's encode_planes, already on the GPU; the policy logits and WDL stay on
   * the GPU */
  run(planes: GpuBufferLike, batch: number): Promise<{ readonly policy: GpuBufferLike; readonly wdl: GpuBufferLike }>;
  dispose?(): void;
}

export interface GpuPmctsOptions {
  /** N, at most 256: deduplication and node allocation run as one workgroup */
  readonly particles: number;
  /** M; the tree holds N·M + 1 nodes */
  readonly iterations: number;
  readonly seed: number;
  readonly maxDepth?: number;
  /** The evaluator's policy temperature (Lc0Evaluator's policyTemperature, 1 for Connect4Evaluator) */
  readonly policyTemperature?: number;
}

/** The deterministic stand-in network of the fake_network kernel, for tests and for runs without ONNX Runtime */
export function fakeGpuNetwork<S extends GameState>(kernels: GpuPmctsKernels<S>, batch: number): GpuPmctsNetwork {
  const policy = createBuffer(kernels.device, batch * kernels.game.policySize * 4, 'pcz-fake-logits');
  const wdl = createBuffer(kernels.device, batch * 3 * 4, 'pcz-fake-wdl');
  return {
    async run(planes, size) {
      await kernels.fakeNetwork(planes, size, policy, wdl);
      return { policy, wdl };
    },
    dispose() {
      policy.destroy();
      wdl.destroy();
    },
  };
}

export class GpuPmcts {
  readonly particles: number;
  readonly iterationBudget: number;
  readonly maxDepth: number;
  readonly policyTemperature: number;
  readonly nodeCapacity: number;
  readonly edgeCapacity: number;
  readonly #kernels: GpuPmctsKernels<GameState>;
  readonly #game: GpuPmctsGame<GameState>;
  readonly #network: GpuPmctsNetwork;
  readonly #buffers: GpuPmctsBuffers;
  readonly #key: number;
  #iteration = 0;

  private constructor(kernels: GpuPmctsKernels<GameState>, network: GpuPmctsNetwork, buffers: GpuPmctsBuffers, options: Required<GpuPmctsOptions>) {
    this.#kernels = kernels;
    this.#game = kernels.game;
    this.#network = network;
    this.#buffers = buffers;
    this.particles = options.particles;
    this.iterationBudget = options.iterations;
    this.maxDepth = options.maxDepth;
    this.policyTemperature = options.policyTemperature;
    this.nodeCapacity = options.particles * options.iterations + 1;
    this.edgeCapacity = this.nodeCapacity * kernels.game.maxMoves;
    this.#key = hash32(options.seed >>> 0);
  }

  // Uploads the root, with whatever the game packs alongside it (chess: its history), and evaluates it (Alg. 2 step 2)
  static async create<S extends GameState>(kernels: GpuPmctsKernels<S>, root: S, network: GpuPmctsNetwork, options: GpuPmctsOptions): Promise<GpuPmcts> {
    const resolved: Required<GpuPmctsOptions> = {
      maxDepth: PMCTS_MAX_DEPTH,
      policyTemperature: 1,
      ...options,
    };
    const { particles, iterations, maxDepth, seed } = resolved;
    if (!Number.isSafeInteger(particles) || particles < 1 || particles > PMCTS_PARTICLE_LIMIT) {
      throw new Error(`particles must be 1 to ${PMCTS_PARTICLE_LIMIT}, received ${String(particles)}`);
    }
    for (const [name, value] of [['iterations', iterations], ['maxDepth', maxDepth]] as const) {
      if (!Number.isSafeInteger(value) || value < 1) throw new Error(`${name} must be a safe integer ≥ 1, received ${String(value)}`);
    }
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) throw new Error(`seed must be a u32, received ${String(seed)}`);
    assertCounterRange(iterations - 1, particles, maxDepth);
    if (root.status().kind !== 'ongoing') throw new Error(`Cannot search a finished game (${root})`);

    const device = kernels.device;
    const game = kernels.game;
    const nodeCapacity = particles * iterations + 1;
    const edgeCapacity = nodeCapacity * game.maxMoves;
    const { positions, legalKeys: rootKeys } = game.packRoot(root, nodeCapacity);
    const nodes = new Uint32Array(NODE_WORDS);
    nodes.set([0, rootKeys.length, KIND_EXPANDED, 1]);
    const edges = new Uint32Array(rootKeys.length * EDGE_WORDS);
    rootKeys.forEach((key, a) => (edges[a * EDGE_WORDS + EDGE_DATA.key] = key));
    const batch = new Uint32Array(batchWords(particles));
    batch[BATCH.nodeCount] = 1;
    batch[BATCH.edgeCount] = rootKeys.length;
    batch[BATCH.nodeCapacity] = nodeCapacity;
    batch[BATCH.edgeCapacity] = edgeCapacity;
    batch[BATCH.maxDepth] = maxDepth;
    const targets = new Uint32Array(particles + 1);
    targets[particles] = 1;

    const sized = (words: number, label: string, initial?: Uint32Array): GpuBufferLike => {
      const buffer = createBuffer(device, words * 4, label);
      if (initial !== undefined) device.queue.writeBuffer(buffer, 0, new Uint8Array(initial.buffer, initial.byteOffset, initial.byteLength));
      return buffer;
    };
    const table = game.policyTable?.();
    const buffers: GpuPmctsBuffers = {
      nodes: sized(nodeCapacity * NODE_WORDS, 'pcz-pmcts-nodes', nodes),
      child: sized(edgeCapacity, 'pcz-pmcts-child', new Uint32Array(rootKeys.length).fill(NONE)),
      thresh: sized(edgeCapacity, 'pcz-pmcts-thresh'),
      stats: sized(nodeCapacity * STAT_WORDS, 'pcz-pmcts-stats'),
      edges: sized(edgeCapacity * EDGE_WORDS, 'pcz-pmcts-edges', edges),
      positions: sized(positions.length, 'pcz-pmcts-positions', positions),
      batch: sized(batch.length, 'pcz-pmcts-batch', batch),
      paths: sized(particles * maxDepth, 'pcz-pmcts-paths'),
      ends: sized(particles * 4, 'pcz-pmcts-ends'),
      selectParams: kernels.createSelectParams(),
      staging: sized(particles * game.record, 'pcz-pmcts-staging'),
      moves: sized(particles * game.moveListWords, 'pcz-pmcts-moves'),
      targets: sized(particles + 1, 'pcz-pmcts-targets', targets),
      planes: sized(particles * game.inputSize, 'pcz-pmcts-planes'),
      ...(table ? { policyTable: sized(table.length, 'pcz-pmcts-policy-table', table) } : {}),
    };
    const search = new GpuPmcts(kernels, network, buffers, resolved);
    await search.#evaluate();
    await kernels.refreshFlagged(buffers, nodeCapacity);
    return search;
  }

  async runIteration(): Promise<void> {
    if (this.#iteration >= this.iterationBudget) {
      throw new Error(`All ${this.iterationBudget} iterations of the tree's capacity have run`);
    }
    const k = this.#kernels;
    const b = this.#buffers;
    const N = this.particles;
    const D = this.maxDepth;
    const params = Uint32Array.of(this.nodeCapacity, this.edgeCapacity, N, D, this.#key, this.#iteration * N * D, 0, 0);
    k.device.queue.writeBuffer(b.selectParams, 0, new Uint8Array(params.buffer));
    await k.select(b, N);
    await k.prepareBatch(b, N);
    await k.expand(b, N);
    await this.#evaluate();
    await k.reweightAndBackup(b, N, this.nodeCapacity);
    await k.refreshFlagged(b, this.nodeCapacity);
    this.#iteration++;
  }

  // Step 8's evaluator call: always a full batch of N, so the network sees one input shape
  async #evaluate(): Promise<void> {
    const k = this.#kernels;
    await k.encode(this.#buffers, this.particles);
    const output = await this.#network.run(this.#buffers.planes, this.particles);
    await k.applyEvaluations(this.#buffers, this.particles, output.policy, output.wdl, this.policyTemperature);
  }

  /** The tree in ParticleMcts.describe()'s form; this is a readback */
  async describe(): Promise<readonly PmctsNodeView[]> {
    const device = this.#kernels.device;
    const b = this.#buffers;
    const header = await readBuffer(device, b.batch, BATCH.expand);
    if (header[BATCH.errors] !== 0) {
      const errors = header[BATCH.errors]!;
      const names = Object.entries(BATCH_ERROR).filter(([, bit]) => (errors & bit) !== 0).map(([name]) => name);
      throw new Error(`The GPU search stopped with errors: ${names.join(', ')}`);
    }
    const nodeCount = header[BATCH.nodeCount]!;
    const edgeCount = header[BATCH.edgeCount]!;
    const nodes = await readBuffer(device, b.nodes, nodeCount * NODE_WORDS);
    const stats = new Float32Array((await readBuffer(device, b.stats, nodeCount * STAT_WORDS)).buffer);
    const { record, parentWord, moveWord } = this.#game;
    const positions = await readBuffer(device, b.positions, nodeCount * record);
    const child = await readBuffer(device, b.child, edgeCount);
    return Array.from({ length: nodeCount }, (_, i): PmctsNodeView => {
      const start = nodes[i * NODE_WORDS]!;
      const count = nodes[i * NODE_WORDS + 1]!;
      const children = Array.from(child.subarray(start, start + count), (c) => (c === NONE ? -1 : c));
      return Object.freeze({
        index: i,
        parent: i === 0 ? -1 : positions[i * record + parentWord]!,
        action: i === 0 ? null : this.#game.moveId(positions[i * record + moveWord]!),
        kind: nodes[i * NODE_WORDS + 2] === KIND_EXPANDED ? 'expanded' : 'terminal',
        rawValue: stats[i * STAT_WORDS + STAT.rawValue]!,
        v: stats[i * STAT_WORDS + STAT.v]!,
        M: stats[i * STAT_WORDS + STAT.M]!,
        children: Object.freeze(children),
      });
    });
  }

  /** ParticleMcts.rootOutput(), in float64 from the GPU's float32 statistics; this is a readback */
  async rootOutput(): Promise<PmctsRootOutput> {
    const view = await this.describe();
    const root = view[0]!;
    const edges = new Float32Array((await readBuffer(this.#kernels.device, this.#buffers.edges, root.children.length * EDGE_WORDS)).buffer);
    const keys = new Uint32Array(edges.buffer);
    const moves = root.children.map((_, a) => this.#game.moveId(keys[a * EDGE_WORDS + EDGE_DATA.key]!));
    const priors = root.children.map((_, a) => edges[a * EDGE_WORDS + EDGE_DATA.prior]!);
    const children = root.children.map((c) => (c === -1 ? null : { q: -view[c]!.v, visits: view[c]!.M }));
    return pmctsRootOutput(moves, priors, root.rawValue, root.v, children);
  }

  dispose(): void {
    for (const buffer of Object.values(this.#buffers)) buffer?.destroy();
  }
}
