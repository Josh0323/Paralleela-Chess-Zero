/**
 * GpuPmcts on the hand-written lc0 network (runResident: planes and outputs stay on the GPU) against ParticleMcts fed by the
 * same network through Lc0Evaluator, and the app's PMCTS Search wrappers over both
 *
 * Needs the model at app/public/models/t1-256x10.onnx (npm run fetch-models); fails rather than skips without it
 * GpuPmcts always evaluates a full batch of N while ParticleMcts evaluates only the unique leaves, so the network runs at different
 * batch sizes for the two. With the f32 network that changes values by ~1e-6 and the trees are identical over 12 iterations, which
 * checks the GPU-resident data path. In f16 (the app's precision) the batch-size noise is ~1e-3 and eventually flips a particle
 * draw, so there the app's Search results are compared instead: measured on Apple M2 at 400 nodes on these five positions, the
 * move and top three always agreed and root visit distributions differed by at most 0.003 in total variation
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { ChessState, Lc0Evaluator, PMCTS_V4_TABLE1_PUCT, type SearchParams } from '../../src/index.js';
import { readAttentionNetwork } from '../../src/engine/lc0/attention-weights.js';
import { acquireSelectionDevice, type AcquiredDevice, type GpuLike } from '../../src/gpu/device.js';
import { GpuChessRules } from '../../src/gpu/chess/rules.js';
import { F16_MIXED, F32 } from '../../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network, type WebGpuLc0Network } from '../../src/gpu/lc0/network.js';
import { GpuPmctsKernels } from '../../src/gpu/pmcts/kernels.js';
import { GpuPmcts, type GpuPmctsNetwork } from '../../src/gpu/pmcts/search.js';
import { createCpuPmctsSearch, createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import { ParticleMcts, type PmctsNodeView } from '../../src/pmcts/particle.js';
import { adapterFlags, loadDawn } from './harness.js';

const NODE_FS = 'node:fs';
const NODE_URL = 'node:url';

let acquired: AcquiredDevice;
let network: WebGpuLc0Network;
let resident: GpuPmctsNetwork;
let network32: WebGpuLc0Network;
let resident32: GpuPmctsNetwork;
let kernels: GpuPmctsKernels;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    const { readFileSync } = (await import(NODE_FS)) as { readFileSync(path: string): Uint8Array };
    const { fileURLToPath } = (await import(NODE_URL)) as { fileURLToPath(url: URL): string };
    const bytes = readFileSync(fileURLToPath(new URL('../../app/public/models/t1-256x10.onnx', import.meta.url)));
    const dawn = await loadDawn();
    acquired = await acquireSelectionDevice(dawn.create(adapterFlags()) as unknown as GpuLike, { optionalFeatures: ['shader-f16'] });
    network = await createWebGpuLc0Network(acquired.device, readAttentionNetwork(bytes), { precision: F16_MIXED });
    resident = { run: (planes, batch) => network.runResident(planes, batch) };
    network32 = await createWebGpuLc0Network(acquired.device, readAttentionNetwork(bytes), { precision: F32 });
    resident32 = { run: (planes, batch) => network32.runResident(planes, batch) };
    kernels = await GpuPmctsKernels.create(await GpuChessRules.create(acquired.device));
  } catch (error) {
    setupError = error;
  }
});

afterAll(async () => {
  await network?.dispose();
  await network32?.dispose();
  acquired?.device.destroy();
});

function ready(): void {
  if (setupError !== null) throw setupError;
}

function difference(cpu: readonly PmctsNodeView[], gpu: readonly PmctsNodeView[]): string | null {
  if (cpu.length !== gpu.length) return `${gpu.length} nodes on the GPU, ${cpu.length} on the CPU`;
  for (let i = 0; i < cpu.length; i++) {
    const c = cpu[i]!;
    const g = gpu[i]!;
    if (c.parent !== g.parent || c.action !== g.action || c.kind !== g.kind || c.children.join() !== g.children.join()) return `structure differs at node ${i}`;
    if (Math.abs(c.rawValue - g.rawValue) > 1e-4 || Math.abs(c.v - g.v) > 1e-4) return `node ${i}: GPU raw ${g.rawValue} v ${g.v}, CPU raw ${c.rawValue} v ${c.v}`;
  }
  return null;
}

const ROOTS: readonly [string, () => ChessState][] = [
  ['the start position', () => ChessState.initial()],
  ['a game with history', () => ChessState.fromSnapshot({ startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', moves: ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'g8f6', 'e1g1', 'f6e4'] })],
  ['a middlegame', () => ChessState.fromFen('r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9')],
];

describe('GpuPmcts on the custom lc0 kernels', () => {
  for (const [name, root] of ROOTS) {
    it(`builds the same tree as ParticleMcts on the same f32 network from ${name}`, async () => {
      ready();
      const options = { particles: 16, iterations: 12, seed: 565, maxDepth: 64 };
      const cpu = await ParticleMcts.create(root(), new Lc0Evaluator(network32), options);
      const gpu = await GpuPmcts.create(kernels, root(), resident32, options);
      try {
        await cpu.run();
        await gpu.run();
        expect(difference(cpu.describe(), await gpu.describe())).toBeNull();
        expect((await gpu.rootOutput()).move).toBe(cpu.rootOutput().move);
      } finally {
        gpu.dispose();
      }
    });
  }

  it("gives the app's f16 GPU and CPU PMCTS searches the same move and nearly the same visits", async () => {
    ready();
    const params: SearchParams = { algorithm: 'puct', backend: 'cpu', nodes: 400, exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0, moveTemperature: 0, seed: 1 };
    const gpuSearch = createGpuPmctsSearch({ device: acquired.device, network: resident, policyTemperature: 1 });
    for (const fen of [
      'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
      'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3',
      'r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9',
      'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
      '6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1',
    ]) {
      const start = ChessState.fromFen(fen).snapshot();
      const gpu = await gpuSearch(start, params, new Lc0Evaluator(network));
      const cpu = await createCpuPmctsSearch()(start, params, new Lc0Evaluator(network));
      expect(gpu.stopReason, fen).toBe('budget');
      expect(gpu.nodes, fen).toBe(400);
      expect(gpu.move, fen).toBe(cpu.move);
      const share = new Map(gpu.children.map((c) => [c.move, c.visits / gpu.nodes]));
      const tv = cpu.children.reduce((sum, c) => sum + Math.abs(c.visits / cpu.nodes - (share.get(c.move) ?? 0)) / 2, 0);
      expect(tv, fen).toBeLessThan(0.03);
    }
  });

  it('stops between iterations when aborted', async () => {
    ready();
    const params: SearchParams = { algorithm: 'puct', backend: 'cpu', nodes: 800, exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0, moveTemperature: 0, seed: 1 };
    const signal = { aborted: false };
    let yields = 0;
    const result = await createGpuPmctsSearch({ device: acquired.device, network: resident, policyTemperature: 1 })(ChessState.initial().snapshot(), params, new Lc0Evaluator(network), {
      signal,
      yieldNow: async () => void (++yields > 3 && (signal.aborted = true)),
    });
    expect(result.stopReason).toBe('aborted');
    expect(result.nodes).toBe(3 * 16);
  });
});
