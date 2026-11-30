// PMCTS v4 Algorithm 2 with every step on the GPU: selection, expansion, evaluation, reweighting, deduplication, backup and
// the next thresholds. The host only queues work and reads nothing back until it asks for the tree or the move.
// ParticleMcts (src/pmcts/particle.ts) is the float64 reference: same tree, node order and draws, values in float32

import type { MoveId } from '../../chess/move.js';
import { legalMoveKeys, makeMove } from '../../chess/mailbox/movegen.js';
import { positionFromFen, type Position } from '../../chess/mailbox/position.js';
import { ChessState, moveIdOf, moveKeyOf } from '../../chess/state.js';
import { compareMoveIds } from '../../chess/move.js';
import { LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import { hash32 } from '../../engine/rng.js';
import { DEFAULT_MAX_DEPTH, KIND_EXPANDED, MAX_EDGES_PER_NODE, PMCTS_ETA } from '../../pmcts/config.js';
import { PmctsError } from '../../pmcts/errors.js';
import type { PmctsNodeView, PmctsRootOutput } from '../../pmcts/particle.js';
import { nodePolicy } from '../../pmcts/policy.js';
import { assertCounterRange } from '../../pmcts/thresholds.js';
import type { GpuBufferLike } from '../device.js';
import { MOVE_LIST_WORDS, NONE, POSITION_WORDS, packPosition } from '../chess/layout.js';
import { lc0PolicyTable } from '../chess/lc0.js';
import { GpuPmctsKernels, type GpuPmctsBuffers } from './kernels.js';
import { BATCH, BATCH_ERROR, EDGE_DATA, EDGE_WORDS, NODE_WORDS, STAT, STAT_WORDS, batchWords } from './layout.js';
import { PMCTS_PARTICLE_LIMIT } from './pmcts.wgsl.js';

export interface GpuPmctsNetwork {
  /** Runs on batch × 112 × 8 × 8 planes already on the GPU; the policy logits and WDL stay on the GPU */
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
  readonly eta?: number;
  /** Lc0Evaluator's policyTemperature */
  readonly policyTemperature?: number;
}

/** The deterministic stand-in network of the fake_network kernel, for tests and for runs without ONNX Runtime */
export function fakeGpuNetwork(kernels: GpuPmctsKernels, batch: number): GpuPmctsNetwork {
  const policy = kernels.rules.createBuffer(batch * LC0_POLICY_SIZE * 4, 'pcz-fake-logits');
  const wdl = kernels.rules.createBuffer(batch * 3 * 4, 'pcz-fake-wdl');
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
  readonly eta: number;
  readonly policyTemperature: number;
  readonly nodeCapacity: number;
  readonly edgeCapacity: number;
  readonly #kernels: GpuPmctsKernels;
  readonly #network: GpuPmctsNetwork;
  readonly #buffers: GpuPmctsBuffers;
  readonly #key: number;
  #iteration = 0;

  private constructor(kernels: GpuPmctsKernels, network: GpuPmctsNetwork, buffers: GpuPmctsBuffers, options: Required<GpuPmctsOptions>) {
    this.#kernels = kernels;
    this.#network = network;
    this.#buffers = buffers;
    this.particles = options.particles;
    this.iterationBudget = options.iterations;
    this.maxDepth = options.maxDepth;
    this.eta = options.eta;
    this.policyTemperature = options.policyTemperature;
    this.nodeCapacity = options.particles * options.iterations + 1;
    this.edgeCapacity = this.nodeCapacity * MAX_EDGES_PER_NODE;
    this.#key = hash32(options.seed >>> 0);
  }

  // Uploads the root, its game history (for repetitions and the network's history planes) and evaluates it (Alg. 2 step 2)
  static async create(kernels: GpuPmctsKernels, root: ChessState, network: GpuPmctsNetwork, options: GpuPmctsOptions): Promise<GpuPmcts> {
    const resolved: Required<GpuPmctsOptions> = {
      maxDepth: DEFAULT_MAX_DEPTH,
      eta: PMCTS_ETA,
      policyTemperature: 1,
      ...options,
    };
    const { particles, iterations, maxDepth, seed } = resolved;
    if (!Number.isSafeInteger(particles) || particles < 1 || particles > PMCTS_PARTICLE_LIMIT) {
      throw new PmctsError('invalid-options', `particles must be 1 to ${PMCTS_PARTICLE_LIMIT}, received ${String(particles)}`);
    }
    for (const [name, value] of [['iterations', iterations], ['maxDepth', maxDepth]] as const) {
      if (!Number.isSafeInteger(value) || value < 1) throw new PmctsError('invalid-options', `${name} must be a safe integer ≥ 1, received ${String(value)}`);
    }
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) throw new PmctsError('invalid-options', `seed must be a u32, received ${String(seed)}`);
    assertCounterRange(iterations - 1, particles, maxDepth);
    if (root.status().kind !== 'ongoing') throw new PmctsError('terminal-root', `Cannot search a finished game (${root.fen()})`);

    const rules = kernels.rules;
    const nodeCapacity = particles * iterations + 1;
    const edgeCapacity = nodeCapacity * MAX_EDGES_PER_NODE;

    const chain: Position[] = [positionFromFen(root.startFen)];
    const keys: number[] = [NONE];
    for (const id of root.history()) {
      keys.push(moveKeyOf(id));
      chain.push(makeMove(chain.at(-1)!, keys.at(-1)!));
    }
    const positions = new Uint32Array((nodeCapacity + chain.length - 1) * POSITION_WORDS);
    packPosition(chain.at(-1)!, positions, 0, chain.length > 1 ? nodeCapacity + chain.length - 2 : NONE, keys.at(-1)!);
    for (let k = 0; k < chain.length - 1; k++) {
      packPosition(chain[k]!, positions, (nodeCapacity + k) * POSITION_WORDS, k === 0 ? NONE : nodeCapacity + k - 1, keys[k]!);
    }

    const rootKeys = legalMoveKeys(chain.at(-1)!);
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
      const buffer = rules.createBuffer(words * 4, label);
      if (initial !== undefined) rules.device.queue.writeBuffer(buffer, 0, new Uint8Array(initial.buffer, initial.byteOffset, initial.byteLength));
      return buffer;
    };
    const table = lc0PolicyTable();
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
      staging: sized(particles * POSITION_WORDS, 'pcz-pmcts-staging'),
      moves: sized(particles * MOVE_LIST_WORDS, 'pcz-pmcts-moves'),
      targets: sized(particles + 1, 'pcz-pmcts-targets', targets),
      planes: sized(particles * LC0_INPUT_SIZE, 'pcz-pmcts-planes'),
      policyTable: sized(table.length, 'pcz-pmcts-policy-table', new Uint32Array(table.buffer)),
    };
    const search = new GpuPmcts(kernels, network, buffers, resolved);
    await search.#evaluate();
    await kernels.refreshFlagged(buffers, nodeCapacity, resolved.eta);
    return search;
  }

  get iterations(): number {
    return this.#iteration;
  }

  async runIteration(): Promise<void> {
    if (this.#iteration >= this.iterationBudget) {
      throw new PmctsError('budget-exhausted', `All ${this.iterationBudget} iterations of the tree's capacity have run`);
    }
    const k = this.#kernels;
    const b = this.#buffers;
    const N = this.particles;
    const D = this.maxDepth;
    const params = Uint32Array.of(this.nodeCapacity, this.edgeCapacity, N, D, this.#key, this.#iteration * N * D, 0, 0);
    k.rules.device.queue.writeBuffer(b.selectParams, 0, new Uint8Array(params.buffer));
    await k.select(b, N);
    await k.prepareBatch(b, N);
    await k.expand(b, N);
    await this.#evaluate();
    await k.reweightAndBackup(b, N, this.nodeCapacity, this.eta);
    await k.refreshFlagged(b, this.nodeCapacity, this.eta);
    this.#iteration++;
  }

  async run(count: number = this.iterationBudget - this.#iteration): Promise<void> {
    for (let i = 0; i < count; i++) await this.runIteration();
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
    const rules = this.#kernels.rules;
    const b = this.#buffers;
    const header = await rules.read(b.batch, BATCH.expand);
    if (header[BATCH.errors] !== 0) {
      const errors = header[BATCH.errors]!;
      const names = Object.entries(BATCH_ERROR).filter(([, bit]) => (errors & bit) !== 0).map(([name]) => name);
      throw new PmctsError('invariant-violation', `The GPU search stopped with errors: ${names.join(', ')}`);
    }
    const nodeCount = header[BATCH.nodeCount]!;
    const edgeCount = header[BATCH.edgeCount]!;
    const nodes = await rules.read(b.nodes, nodeCount * NODE_WORDS);
    const stats = new Float32Array((await rules.read(b.stats, nodeCount * STAT_WORDS)).buffer);
    const positions = await rules.read(b.positions, nodeCount * POSITION_WORDS);
    const child = await rules.read(b.child, edgeCount);
    return Array.from({ length: nodeCount }, (_, i): PmctsNodeView => {
      const start = nodes[i * NODE_WORDS]!;
      const count = nodes[i * NODE_WORDS + 1]!;
      const children = Array.from(child.subarray(start, start + count), (c) => (c === NONE ? -1 : c));
      return Object.freeze({
        index: i,
        parent: i === 0 ? -1 : positions[i * POSITION_WORDS + 12]!,
        action: i === 0 ? null : moveIdOf(positions[i * POSITION_WORDS + 13]!),
        kind: nodes[i * NODE_WORDS + 2] === KIND_EXPANDED ? 'expanded' : 'terminal',
        rawValue: stats[i * STAT_WORDS + STAT.rawValue]!,
        v: stats[i * STAT_WORDS + STAT.v]!,
        M: stats[i * STAT_WORDS + STAT.M]!,
        children: Object.freeze(children),
      });
    });
  }

  /** ParticleMcts.rootOutput() (Eqs. 50–51), in float64 from the GPU's float32 statistics; this is a readback */
  async rootOutput(): Promise<PmctsRootOutput> {
    const view = await this.describe();
    const root = view[0]!;
    const edges = new Float32Array((await this.#kernels.rules.read(this.#buffers.edges, root.children.length * EDGE_WORDS)).buffer);
    const keys = new Uint32Array(edges.buffer);
    const priors = root.children.map((_, a) => edges[a * EDGE_WORDS + EDGE_DATA.prior]!);
    const children = root.children.map((c) => (c === -1 ? null : { q: -view[c]!.v, visits: view[c]!.M }));
    const policy = nodePolicy({ priors, rawValue: root.rawValue, children, eta: this.eta });
    const searchPolicy = policy.logTarget.map((l) => Math.exp(l));
    const visitedMass = children.reduce((sum, c, a) => (c === null ? sum : sum + searchPolicy[a]!), 0);
    const rows = root.children.map((c, a) => {
      const stat = children[a]!;
      return Object.freeze({
        move: moveIdOf(keys[a * EDGE_WORDS + EDGE_DATA.key]!) as MoveId,
        prior: priors[a]!,
        visits: stat === null ? 0 : stat.visits,
        q: stat === null ? null : stat.q,
        searchPolicy: searchPolicy[a]!,
        visitedPolicy: c === -1 || visitedMass === 0 ? 0 : searchPolicy[a]! / visitedMass,
      });
    });
    const visited = rows.filter((r) => r.visits > 0);
    if (visited.length === 0) {
      const best = [...rows].sort((x, y) => y.prior - x.prior || compareMoveIds(x.move, y.move))[0]!;
      return Object.freeze({ move: best.move, value: root.v, children: Object.freeze(rows) });
    }
    const best = [...visited].sort((x, y) => y.visitedPolicy - x.visitedPolicy || y.visits - x.visits || compareMoveIds(x.move, y.move))[0]!;
    return Object.freeze({ move: best.move, value: visited.reduce((sum, r) => sum + r.visitedPolicy * r.q!, 0), children: Object.freeze(rows) });
  }

  dispose(): void {
    for (const buffer of Object.values(this.#buffers)) buffer.destroy();
  }
}
