// The whole PMCTS iteration on the GPU against ParticleMcts, the float64 reference: same root, seed and network outputs
// Both sides use a fake network whose outputs are a hash of the encoded planes, which the GPU and CPU produce bit for bit
// Run: PCZ_GPU_ADAPTER="<dawn adapter name>" PCZ_GPU_BACKEND=<d3d12|vulkan|metal> npx vitest run --config vitest.gpu.config.ts test/gpu/pmcts-loop.gpu-test.ts

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import type { AcquiredDevice } from '../../src/gpu/device.js';
import { GpuChessRules } from '../../src/gpu/chess/rules.js';
import { GpuPmctsKernels } from '../../src/gpu/pmcts/kernels.js';
import { GpuPmcts, fakeGpuNetwork } from '../../src/gpu/pmcts/search.js';
import { ChessState, LC0_INPUT_SIZE, LC0_POLICY_SIZE, Lc0Evaluator, hash32, type Lc0Network } from '../../src/index.js';
import { ParticleMcts, type PmctsNodeView } from '../../src/pmcts/particle.js';
import { acquire, loadDawn } from './harness.js';

let acquired: AcquiredDevice | null = null;
let kernels: GpuPmctsKernels | null = null;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    acquired = await acquire(await loadDawn());
    kernels = await GpuPmctsKernels.create(await GpuChessRules.create(acquired.device));
  } catch (error) {
    setupError = error;
  }
});
afterAll(() => acquired?.device.destroy());

function gpu(): GpuPmctsKernels {
  if (setupError !== null) throw setupError;
  if (kernels === null) throw new Error('GPU PMCTS kernels are not ready');
  return kernels;
}

// The CPU twin of the fake_network kernel
function fakeCpuNetwork(): Lc0Network {
  return {
    async run(planes, batch) {
      const bits = new Uint32Array(planes.buffer, planes.byteOffset, planes.length);
      const policy = new Float32Array(batch * LC0_POLICY_SIZE);
      const wdl = new Float32Array(batch * 3);
      for (let b = 0; b < batch; b++) {
        let h = 0x811c9dc5;
        for (let i = 0; i < LC0_INPUT_SIZE; i++) {
          const x = bits[b * LC0_INPUT_SIZE + i]!;
          if (x !== 0) h = hash32((h ^ hash32((i ^ x) >>> 0)) >>> 0);
        }
        for (let j = 0; j < LC0_POLICY_SIZE; j++) {
          policy[b * LC0_POLICY_SIZE + j] = (hash32((h ^ Math.imul(j, 0x9e3779b9)) >>> 0) >>> 8) * 2 ** -22 - 2;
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
    if (c.parent !== g.parent || c.action !== g.action || c.kind !== g.kind || c.children.join() !== g.children.join()) {
      return `node ${i}: GPU ${g.parent}/${g.action}/${g.kind}/[${g.children.join()}], CPU ${c.parent}/${c.action}/${c.kind}/[${c.children.join()}]`;
    }
    if (Math.abs(c.rawValue - g.rawValue) > 1e-6 || Math.abs(c.v - g.v) > 1e-4 || Math.abs(c.M - g.M) > 1e-4 * c.M) {
      return `node ${i}: GPU raw ${g.rawValue} v ${g.v} M ${g.M}, CPU raw ${c.rawValue} v ${c.v} M ${c.M}`;
    }
  }
  return null;
}

const ROOTS: readonly [string, () => ChessState][] = [
  ['the start position', () => ChessState.initial()],
  ['Kiwipete', () => ChessState.fromFen('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1')],
  ['a game with history', () => ChessState.fromSnapshot({ startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', moves: ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'g8f6', 'e1g1', 'f6e4'] })],
  // Ra8 mates at once, so particles create a checkmate node and later end at it (terminal trajectories)
  ['a back-rank mate in one', () => ChessState.fromFen('6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1')],
];

describe('GpuPmcts against ParticleMcts', () => {
  for (const [name, makeRoot] of ROOTS) {
    for (const particles of [16, 64, 256]) {
      it(`builds the same tree from ${name} with ${particles} particles`, async () => {
        const iterations = 6;
        const options = { particles, iterations, seed: 565, maxDepth: 64 };
        const cpu = await ParticleMcts.create(makeRoot(), new Lc0Evaluator(fakeCpuNetwork()), options);
        const network = fakeGpuNetwork(gpu(), particles);
        const search = await GpuPmcts.create(gpu(), makeRoot(), network, options);
        try {
          expect(difference(cpu.describe(), await search.describe()), 'after the root evaluation').toBeNull();
          for (let i = 0; i < iterations; i++) {
            await cpu.runIteration();
            await search.runIteration();
            expect(difference(cpu.describe(), await search.describe()), `after iteration ${i}`).toBeNull();
          }
          expect(cpu.describe().length).toBeGreaterThan(Math.min(particles, 40));
          if (name === 'a back-rank mate in one') expect(cpu.describe().some((n) => n.kind === 'terminal')).toBe(true);
          expect((await search.rootOutput()).move).toBe(cpu.rootOutput().move);
        } finally {
          search.dispose();
          network.dispose?.();
        }
      });
    }
  }
});
