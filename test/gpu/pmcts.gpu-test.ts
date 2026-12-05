// GpuPmcts against ParticleMcts, its float64 CPU reference: same root, seed and network, so the same tree
// The real-network tests need app/public/models/t1-256x10.onnx (see the README) and fail without it; Connect 4 uses the fake
// network only, since its network runs in ONNX Runtime

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { COLUMNS } from '../../src/connect4/state.js';
import { readAttentionNetwork } from '../../src/engine/lc0/attention-weights.js';
import { CHESS_PMCTS } from '../../src/gpu/chess/pmcts.js';
import { CONNECT4_PMCTS } from '../../src/gpu/connect4/pmcts.js';
import { acquireDevice, type AcquiredDevice, type GpuLike } from '../../src/gpu/device.js';
import { F16_MIXED, F32 } from '../../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network, type WebGpuLc0Network } from '../../src/gpu/lc0/network.js';
import { GpuPmctsKernels } from '../../src/gpu/pmcts/kernels.js';
import { GpuPmcts, fakeGpuNetwork, type GpuPmctsNetwork } from '../../src/gpu/pmcts/search.js';
import { createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import {
  CONNECT4_INPUT_SIZE,
  ChessState,
  Connect4Evaluator,
  Connect4State,
  LC0_INPUT_SIZE,
  LC0_POLICY_SIZE,
  Lc0Evaluator,
  MUZERO_EXPLORATION,
  hash32,
  type SearchParams,
} from '../../src/index.js';
import { ParticleMcts, type PmctsNodeView } from '../../src/pmcts/particle.js';
import { createCpuPmctsSearch } from '../../src/pmcts/search.js';
import { adapterFlags, loadDawn } from './harness.js';

let acquired: AcquiredDevice;
let kernels: GpuPmctsKernels<ChessState>;
let connect4: GpuPmctsKernels<Connect4State>;
let network16: WebGpuLc0Network;
let network32: WebGpuLc0Network;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    const { readFileSync } = (await import('node:' + 'fs')) as { readFileSync(path: string): Uint8Array };
    const { fileURLToPath } = (await import('node:' + 'url')) as { fileURLToPath(url: URL): string };
    const weights = readAttentionNetwork(readFileSync(fileURLToPath(new URL('../../app/public/models/t1-256x10.onnx', import.meta.url))));
    acquired = await acquireDevice((await loadDawn()).create(adapterFlags()) as unknown as GpuLike, { optionalFeatures: ['shader-f16'] });
    kernels = await GpuPmctsKernels.create(acquired.device, CHESS_PMCTS);
    connect4 = await GpuPmctsKernels.create(acquired.device, CONNECT4_PMCTS);
    network16 = await createWebGpuLc0Network(acquired.device, weights, { precision: F16_MIXED });
    network32 = await createWebGpuLc0Network(acquired.device, weights, { precision: F32 });
  } catch (error) {
    setupError = error;
  }
});

afterAll(async () => {
  await network16?.dispose();
  await network32?.dispose();
  acquired?.device.destroy();
});

function ready(): void {
  if (setupError !== null) throw setupError;
}

const resident = (network: WebGpuLc0Network): GpuPmctsNetwork => ({ run: (planes, batch) => network.runResident(planes, batch) });

// The CPU twin of the fake_network kernel: outputs are a hash of the encoded planes
function fakeCpuNetwork(inputSize = LC0_INPUT_SIZE, policySize = LC0_POLICY_SIZE) {
  return {
    async run(planes: Float32Array, batch: number) {
      const bits = new Uint32Array(planes.buffer, planes.byteOffset, planes.length);
      const policy = new Float32Array(batch * policySize);
      const wdl = new Float32Array(batch * 3);
      for (let b = 0; b < batch; b++) {
        let h = 0x811c9dc5;
        for (let i = 0; i < inputSize; i++) {
          const x = bits[b * inputSize + i]!;
          if (x !== 0) h = hash32((h ^ hash32((i ^ x) >>> 0)) >>> 0);
        }
        for (let j = 0; j < policySize; j++) {
          policy[b * policySize + j] = (hash32((h ^ Math.imul(j, 0x9e3779b9)) >>> 0) >>> 8) * 2 ** -22 - 2;
        }
        const w = ((h >>> 16) & 255) / 512;
        const l = (h >>> 24) / 512;
        wdl.set([w, 1 - w - l, l], b * 3);
      }
      return { policy, wdl };
    },
  };
}

// Structure must match exactly; values to float32 precision
function difference(cpu: readonly PmctsNodeView[], gpu: readonly PmctsNodeView[]): string | null {
  if (cpu.length !== gpu.length) return `${gpu.length} nodes on the GPU, ${cpu.length} on the CPU`;
  for (let i = 0; i < cpu.length; i++) {
    const c = cpu[i]!;
    const g = gpu[i]!;
    if (c.parent !== g.parent || c.action !== g.action || c.kind !== g.kind || c.children.join() !== g.children.join()) return `structure differs at node ${i}`;
    if (Math.abs(c.rawValue - g.rawValue) > 1e-4 || Math.abs(c.v - g.v) > 1e-4 || Math.abs(c.M - g.M) > 1e-4 * c.M) {
      return `node ${i}: GPU raw ${g.rawValue} v ${g.v} M ${g.M}, CPU raw ${c.rawValue} v ${c.v} M ${c.M}`;
    }
  }
  return null;
}

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const HISTORY = () => ChessState.fromSnapshot({ startFen: START, moves: ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'g8f6', 'e1g1', 'f6e4'] });
// Ra8 mates at once, so particles end at a checkmate node
const BACK_RANK = '6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1';
const PARAMS: SearchParams = { nodes: 400, exploration: MUZERO_EXPLORATION, unvisitedValue: 0, seed: 565 };

describe('GpuPmcts builds the same tree as ParticleMcts', () => {
  const roots: readonly [string, () => ChessState][] = [
    ['the start position', () => ChessState.initial()],
    ['a game with history', HISTORY],
    ['a back-rank mate in one', () => ChessState.fromFen(BACK_RANK)],
  ];
  for (const [name, root] of roots) {
    for (const particles of [16, 256]) {
      it(`with the fake network from ${name}, ${particles} particles`, async () => {
        ready();
        const options = { particles, iterations: 6, seed: 565, maxDepth: 64 };
        const cpu = await ParticleMcts.create(root(), new Lc0Evaluator(fakeCpuNetwork()), options);
        const network = fakeGpuNetwork(kernels, particles);
        const gpu = await GpuPmcts.create(kernels, root(), network, options);
        try {
          for (let i = 0; i < options.iterations; i++) {
            await cpu.runIteration();
            await gpu.runIteration();
            expect(difference(cpu.describe(), await gpu.describe()), `after iteration ${i}`).toBeNull();
          }
          expect((await gpu.rootOutput()).move).toBe(cpu.rootOutput().move);
        } finally {
          gpu.dispose();
          network.dispose?.();
        }
      });
    }
  }

  it('with the f32 lc0 network from a game with history', async () => {
    ready();
    const options = { particles: 16, iterations: 12, seed: 565, maxDepth: 64 };
    const cpu = await ParticleMcts.create(HISTORY(), new Lc0Evaluator(network32), options);
    const gpu = await GpuPmcts.create(kernels, HISTORY(), resident(network32), options);
    try {
      for (let i = 0; i < options.iterations; i++) {
        await cpu.runIteration();
        await gpu.runIteration();
      }
      expect(difference(cpu.describe(), await gpu.describe())).toBeNull();
      expect((await gpu.rootOutput()).move).toBe(cpu.rootOutput().move);
    } finally {
      gpu.dispose();
    }
  });
});

describe('GpuPmcts builds the same Connect 4 tree as ParticleMcts', () => {
  // '112233' leaves a win in column 4; the 38 moves leave four cells, and lines from there end in wins and in draws
  const roots: readonly [string, string][] = [
    ['the empty board', ''],
    ['a win in one', '112233'],
    ['a nearly full board', '34157634375655574445121271477613126622'],
  ];
  for (const [name, moves] of roots) {
    for (const particles of [16, 256]) {
      it(`with the fake network from ${name}, ${particles} particles`, async () => {
        ready();
        const options = { particles, iterations: 6, seed: 565, maxDepth: 64 };
        const cpu = await ParticleMcts.create(Connect4State.fromMoves(moves), new Connect4Evaluator(fakeCpuNetwork(CONNECT4_INPUT_SIZE, COLUMNS)), options);
        const network = fakeGpuNetwork(connect4, particles);
        const gpu = await GpuPmcts.create(connect4, Connect4State.fromMoves(moves), network, options);
        try {
          for (let i = 0; i < options.iterations; i++) {
            await cpu.runIteration();
            await gpu.runIteration();
            expect(difference(cpu.describe(), await gpu.describe()), `after iteration ${i}`).toBeNull();
          }
          expect((await gpu.rootOutput()).move).toBe(cpu.rootOutput().move);
        } finally {
          gpu.dispose();
          network.dispose?.();
        }
      });
    }
  }

  it('reach terminal nodes of both kinds from the nearly full board', async () => {
    ready();
    const options = { particles: 64, iterations: 6, seed: 565, maxDepth: 64 };
    const network = fakeGpuNetwork(connect4, options.particles);
    const gpu = await GpuPmcts.create(connect4, Connect4State.fromMoves(roots[2]![1]), network, options);
    try {
      for (let i = 0; i < options.iterations; i++) await gpu.runIteration();
      const terminals = (await gpu.describe()).filter((node) => node.kind === 'terminal').map((node) => node.rawValue);
      expect(new Set(terminals)).toEqual(new Set([-1, 0]));
    } finally {
      gpu.dispose();
      network.dispose?.();
    }
  });

  it("the app's search plays the win in one", async () => {
    ready();
    const network = fakeGpuNetwork(connect4, 16);
    try {
      const search = createGpuPmctsSearch(CONNECT4_PMCTS, { device: acquired.device, network, policyTemperature: 1 }, 16);
      const result = await search(Connect4State.fromMoves('112233'), PARAMS, new Connect4Evaluator(fakeCpuNetwork(CONNECT4_INPUT_SIZE, COLUMNS)));
      expect([result.stopReason, result.nodes, result.move]).toEqual(['budget', 400, '4']);
    } finally {
      network.dispose?.();
    }
  });
});

describe("the app's PMCTS searches on the f16 network", () => {
  // f16 batch-size noise eventually flips a particle draw, so GPU and CPU are compared by move and visit share
  it('agree on the move, with root visits within 0.03 total variation', async () => {
    ready();
    const gpuSearch = createGpuPmctsSearch(CHESS_PMCTS, { device: acquired.device, network: resident(network16), policyTemperature: 1 });
    for (const fen of [START, 'r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9', BACK_RANK]) {
      const start = ChessState.fromFen(fen);
      const gpu = await gpuSearch(start, PARAMS, new Lc0Evaluator(network16));
      const cpu = await createCpuPmctsSearch()(start, PARAMS, new Lc0Evaluator(network16));
      expect([gpu.stopReason, gpu.nodes, gpu.move], fen).toEqual(['budget', 400, cpu.move]);
      const share = new Map(gpu.children.map((c) => [c.move, c.visits / gpu.nodes]));
      const tv = cpu.children.reduce((sum, c) => sum + Math.abs(c.visits / cpu.nodes - (share.get(c.move) ?? 0)) / 2, 0);
      expect(tv, fen).toBeLessThan(0.03);
    }
  });

  it('stops between iterations when aborted', async () => {
    ready();
    const signal = { aborted: false };
    let yields = 0;
    const search = createGpuPmctsSearch(CHESS_PMCTS, { device: acquired.device, network: resident(network16), policyTemperature: 1 });
    const result = await search(ChessState.initial(), { ...PARAMS, nodes: 800 }, new Lc0Evaluator(network16), {
      signal,
      yieldNow: async () => void (++yields > 3 && (signal.aborted = true)),
    });
    expect([result.stopReason, result.nodes]).toEqual(['aborted', 3 * 16]);
  });
});
