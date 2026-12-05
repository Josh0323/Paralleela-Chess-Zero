// Gordon's WebGPU lc0 network against ONNX Runtime's CPU output for the same model, on identical float32 planes
// Needs app/public/models/t1-256x10.onnx (npm run fetch-models); fails rather than skips without it

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import {
  ChessState,
  LC0_INPUT_SIZE,
  LC0_POLICY_SIZE,
  createOrtNetwork,
  encodeClassical112,
  lc0PolicyIndex,
  positionFens,
  type Lc0Network,
  type Lc0NetworkOutput,
  type OrtSessionLike,
  type OrtTensorConstructor,
} from '../../src/index.js';
import { readAttentionNetwork } from '../../src/engine/lc0/attention-weights.js';
import { acquireDevice, type AcquiredDevice, type GpuLike } from '../../src/gpu/device.js';
import { F16_MIXED } from '../../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network, type WebGpuLc0Network } from '../../src/gpu/lc0/network.js';
import { LC0_REFERENCE_POSITIONS } from '../fixtures/lc0-reference.js';
import { adapterFlags, loadDawn } from './harness.js';

interface NodeModules {
  existsSync(path: string): boolean;
  readFileSync(path: string): Uint8Array;
  fileURLToPath(url: URL): string;
}
interface OrtNode {
  readonly InferenceSession: { create(path: string): Promise<OrtSessionLike> };
  readonly Tensor: OrtTensorConstructor;
}

// Measured on Apple M2 / Metal: policy 1.1e-5, WDL 1.2e-6, moves left 1.3e-4; about 10x margin
const TOLERANCE = { policy: 1e-4, wdl: 1e-5, movesLeft: 2e-3 };
// The app's f16 mode, measured on Apple M2: logits 2.1e-2, priors 0.49 points, W - L 1.6e-3, moves left 0.09; about 2.5x margin
const F16_BOUNDS = { logit: 0.05, priorPoints: 1.2, value: 5e-3, movesLeft: 0.25 };

let acquired: AcquiredDevice;
let weightsBytes: Uint8Array;
let network: WebGpuLc0Network;
let reference: Lc0Network;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    const { existsSync, readFileSync } = (await import('node:' + 'fs')) as NodeModules;
    const { fileURLToPath } = (await import('node:' + 'url')) as NodeModules;
    const modelPath = fileURLToPath(new URL('../../app/public/models/t1-256x10.onnx', import.meta.url));
    if (!existsSync(modelPath)) throw new Error(`Model ${modelPath} is missing; run npm run fetch-models`);
    const ort = (await import('onnxruntime-' + 'node')) as OrtNode;
    reference = createOrtNetwork(await ort.InferenceSession.create(modelPath), ort.Tensor);
    const dawn = await loadDawn();
    acquired = await acquireDevice(dawn.create(adapterFlags()) as unknown as GpuLike, { optionalFeatures: ['shader-f16'] });
    weightsBytes = readFileSync(modelPath);
    // A small first capacity, so growing the activation buffers is tested too
    network = await createWebGpuLc0Network(acquired.device, readAttentionNetwork(weightsBytes), { initialCapacity: 4 });
  } catch (error) {
    setupError = error;
  }
});

afterAll(async () => {
  await network?.dispose();
  await reference?.dispose?.();
  acquired?.device.destroy();
});

// Vitest reports tests as skipped when beforeAll throws, so every test rethrows the setup error
function ready(): void {
  if (setupError !== null) throw setupError;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  expect(a.length).toBe(b.length);
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i]! - b[i]!);
    if (!(d <= max)) max = d; // NaN propagates as a failure
  }
  return max;
}

function expectClose(actual: Lc0NetworkOutput, expected: Lc0NetworkOutput): void {
  expect(maxAbsDiff(actual.policy, expected.policy)).toBeLessThanOrEqual(TOLERANCE.policy);
  expect(maxAbsDiff(actual.wdl, expected.wdl)).toBeLessThanOrEqual(TOLERANCE.wdl);
  expect(maxAbsDiff(actual.movesLeft!, expected.movesLeft!)).toBeLessThanOrEqual(TOLERANCE.movesLeft);
}

// Seeded random games, restarted every 30 plies, so batches mix openings, middlegames and history padding
function randomGamePositions(count: number, seed: number): ChessState[] {
  const states: ChessState[] = [];
  let state = ChessState.initial();
  let s = seed;
  const next = (): number => (s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32;
  while (states.length < count) {
    states.push(state);
    const moves = state.legalMoves();
    state = moves.length === 0 || states.length % 30 === 0 ? ChessState.initial() : state.play(moves[Math.floor(next() * moves.length)]!);
  }
  return states;
}

function encode(states: readonly ChessState[]): Float32Array {
  const planes = new Float32Array(states.length * LC0_INPUT_SIZE);
  states.forEach((state, i) => encodeClassical112(positionFens(state), planes, i * LC0_INPUT_SIZE));
  return planes;
}

describe('WebGPU lc0 network', () => {
  it('matches ONNX Runtime on the lc0 reference positions in one batch', async () => {
    ready();
    const planes = encode(LC0_REFERENCE_POSITIONS.map((p) => ChessState.fromSnapshot({ startFen: p.fen, moves: p.moves })));
    expectClose(await network.run(planes, LC0_REFERENCE_POSITIONS.length), await reference.run(planes, LC0_REFERENCE_POSITIONS.length));
  });

  it('matches ONNX Runtime at batch sizes 1, 7, 64 and 1 again, growing its buffers', async () => {
    ready();
    const states = randomGamePositions(64, 2026);
    for (const batch of [1, 7, 64, 1]) {
      const planes = encode(states.slice(0, batch));
      expectClose(await network.run(planes, batch), await reference.run(planes, batch));
    }
    expect(network.capacity).toBeGreaterThanOrEqual(64);
  });

  it('gives each position the same result alone as in a batch, and is deterministic', async () => {
    ready();
    const states = randomGamePositions(16, 7);
    const batched = await network.run(encode(states), states.length);
    const again = await network.run(encode(states), states.length);
    expect(Array.from(again.policy)).toEqual(Array.from(batched.policy));
    for (const i of [0, 5, 15]) {
      const single = await network.run(encode([states[i]!]), 1);
      expect(maxAbsDiff(single.policy, batched.policy.subarray(i * LC0_POLICY_SIZE, (i + 1) * LC0_POLICY_SIZE))).toBeLessThanOrEqual(TOLERANCE.policy);
      expect(maxAbsDiff(single.wdl, batched.wdl.subarray(3 * i, 3 * i + 3))).toBeLessThanOrEqual(TOLERANCE.wdl);
    }
  });

  it("stays within the measured error in the app's f16 mode and keeps every top move", async () => {
    ready();
    expect(acquired.device.features?.has('shader-f16'), 'this adapter has no shader-f16').toBe(true);
    const f16 = await createWebGpuLc0Network(acquired.device, readAttentionNetwork(weightsBytes), { precision: F16_MIXED });
    try {
      const states = [
        ...LC0_REFERENCE_POSITIONS.map((p) => ChessState.fromSnapshot({ startFen: p.fen, moves: p.moves })),
        ...randomGamePositions(64, 5),
      ].filter((state) => state.legalMoves().length > 0);
      const planes = encode(states);
      const actual = await f16.run(planes, states.length);
      const expected = await reference.run(planes, states.length);
      expect(maxAbsDiff(actual.policy, expected.policy)).toBeLessThanOrEqual(F16_BOUNDS.logit);
      expect(maxAbsDiff(actual.movesLeft!, expected.movesLeft!)).toBeLessThanOrEqual(F16_BOUNDS.movesLeft);
      states.forEach((state, i) => {
        const indices = state.legalMoves().map((move) => lc0PolicyIndex(move, state.sideToMove));
        const priors = (out: Lc0NetworkOutput): number[] => {
          const logits = indices.map((index) => out.policy[i * LC0_POLICY_SIZE + index]!);
          const max = Math.max(...logits);
          const weights = logits.map((x) => Math.exp(x - max));
          const sum = weights.reduce((a, b) => a + b, 0);
          return weights.map((w) => w / sum);
        };
        const [a, e] = [priors(actual), priors(expected)];
        expect(Math.max(...a.map((p, j) => Math.abs(p - e[j]!))) * 100, `priors of position ${i}`).toBeLessThanOrEqual(F16_BOUNDS.priorPoints);
        expect(a.indexOf(Math.max(...a)), `top move of position ${i}`).toBe(e.indexOf(Math.max(...e)));
        const value = (out: Lc0NetworkOutput): number => out.wdl[3 * i]! - out.wdl[3 * i + 2]!;
        expect(Math.abs(value(actual) - value(expected)), `value of position ${i}`).toBeLessThanOrEqual(F16_BOUNDS.value);
      });
    } finally {
      await f16.dispose();
    }
  });
});
