/**
 * The hand-written WebGPU lc0 network (src/gpu/lc0) against ONNX Runtime's CPU output for the same model, and against lc0 itself
 *
 * Needs the model at app/public/models/t1-256x10.onnx (npm run fetch-models); like every GPU test, this fails rather than skips without it
 * Inputs are identical float32 planes for both networks, so any difference is the networks' own arithmetic
 *
 * Run: npm run test:gpu
 */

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
import { acquireSelectionDevice, type AcquiredDevice, type GpuLike } from '../../src/gpu/device.js';
import { F16, F16_F32_ACCUMULATE, F16_MIXED, type Precision } from '../../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network, type WebGpuLc0Network } from '../../src/gpu/lc0/network.js';
import { LC0_REFERENCE_POSITIONS } from '../fixtures/lc0-reference.js';
import { lc0Priors } from '../helpers/lc0-numerics.js';
import { adapterFlags, loadDawn } from './harness.js';

interface NodeFs {
  existsSync(path: string): boolean;
  readFileSync(path: string): Uint8Array;
}
interface NodeUrl {
  fileURLToPath(url: URL): string;
}
interface OrtNode {
  readonly InferenceSession: { create(path: string): Promise<OrtSessionLike> };
  readonly Tensor: OrtTensorConstructor;
}
// Node's and onnxruntime-node's types are left out of tsconfig, so these modules are imported through variable specifiers
const NODE_FS = 'node:fs';
const NODE_URL = 'node:url';
const ORT_NODE = 'onnxruntime-node';

/**
 * Largest absolute differences allowed from ONNX Runtime's CPU float32 output
 * Measured on Apple M2 / Metal: policy 1.1e-5, WDL 1.2e-6, moves left 1.3e-4 (on values near 185); these leave about 10× margin
 */
const TOLERANCE = { policy: 1e-4, wdl: 1e-5, movesLeft: 2e-3 };
/** lc0's print precision plus float32 noise, as in test/engine/lc0/reference.test.ts */
const LC0_TOLERANCE = { percent: 0.006, value: 3e-5, movesLeft: 0.06 };

/**
 * f16 modes, against the same float32 ONNX Runtime output. Measured on Apple M2 / Metal over the reference set plus 64 game positions:
 * - f16 storage, f32 accumulation: logits 2.0e-2, priors 0.43 points, W − L 2.6e-3, moves left 0.22; every top move kept
 * - f16 storage, mixed accumulation: logits 2.1e-2, priors 0.49 points, W − L 1.6e-3, moves left 0.09; every top move kept
 * - f16 throughout: logits 0.10, priors 3.1 points, W − L 7.6e-3, moves left 0.32; 2 of 82 top moves changed, so only bounded
 * Bounds leave about 2.5× margin
 */
const F16_CASES: readonly {
  readonly name: string;
  readonly precision: Precision;
  readonly logit: number;
  readonly priorPoints: number;
  readonly value: number;
  readonly movesLeft: number;
  readonly keepsTopMoves: boolean;
}[] = [
  { name: 'f16 storage, f32 accumulation', precision: F16_F32_ACCUMULATE, logit: 0.05, priorPoints: 1, value: 7e-3, movesLeft: 0.5, keepsTopMoves: true },
  { name: 'f16 storage, mixed accumulation', precision: F16_MIXED, logit: 0.05, priorPoints: 1.2, value: 5e-3, movesLeft: 0.25, keepsTopMoves: true },
  { name: 'f16', precision: F16, logit: 0.25, priorPoints: 8, value: 0.03, movesLeft: 1, keepsTopMoves: false },
];

let acquired: AcquiredDevice;
let weightsBytes: Uint8Array;
let network: WebGpuLc0Network;
let reference: Lc0Network;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    const { existsSync, readFileSync } = (await import(NODE_FS)) as NodeFs;
    const { fileURLToPath } = (await import(NODE_URL)) as NodeUrl;
    const modelPath = fileURLToPath(new URL('../../app/public/models/t1-256x10.onnx', import.meta.url));
    if (!existsSync(modelPath)) throw new Error(`Model ${modelPath} is missing; run npm run fetch-models`);
    const ort = (await import(ORT_NODE)) as OrtNode;
    reference = createOrtNetwork(await ort.InferenceSession.create(modelPath), ort.Tensor);
    const dawn = await loadDawn();
    acquired = await acquireSelectionDevice(dawn.create(adapterFlags()) as unknown as GpuLike, { optionalFeatures: ['shader-f16'] });
    weightsBytes = readFileSync(modelPath);
    // A small first capacity, so the tests also exercise growing the activation buffers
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

/** Vitest reports tests as skipped when beforeAll throws, so setup errors are rethrown by every test instead */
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

/** Positions from a seeded random game, restarted every 30 plies, so batches mix openings, middlegames and history padding */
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

  it("matches lc0's own printed output on the reference positions", async () => {
    ready();
    const positions = LC0_REFERENCE_POSITIONS.filter((p) => p.knownDifference === undefined);
    const states = positions.map((p) => ChessState.fromSnapshot({ startFen: p.fen, moves: p.moves }));
    const output = await network.run(encode(states), states.length);
    positions.forEach((position, i) => {
      const state = states[i]!;
      const logits = output.policy.subarray(i * LC0_POLICY_SIZE, (i + 1) * LC0_POLICY_SIZE);
      const indices = state.legalMoves().map((move) => lc0PolicyIndex(move, state.sideToMove));
      const priors = new Map(lc0Priors(logits, indices).map((p, j) => [indices[j]!, p]));
      for (const entry of position.policy) {
        expect(Math.abs(100 * priors.get(entry.index)! - entry.percent), `${position.name} ${entry.lc0Move}`).toBeLessThanOrEqual(LC0_TOLERANCE.percent);
      }
      const [w, , l] = output.wdl.subarray(3 * i, 3 * i + 3);
      expect(Math.abs(w! - l! - position.value), position.name).toBeLessThanOrEqual(LC0_TOLERANCE.value);
      expect(Math.abs(output.movesLeft![i]! - position.movesLeft), position.name).toBeLessThanOrEqual(LC0_TOLERANCE.movesLeft);
    });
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

  it('serializes concurrent calls, each getting its own batch back', async () => {
    ready();
    const states = randomGamePositions(12, 99);
    const parts = [states.slice(0, 3), states.slice(3, 4), states.slice(4, 12)];
    const outputs = await Promise.all(parts.map((part) => network.run(encode(part), part.length)));
    const whole = await reference.run(encode(states), states.length);
    let offset = 0;
    parts.forEach((part, i) => {
      const n = part.length;
      expectClose(outputs[i]!, {
        policy: whole.policy.subarray(offset * LC0_POLICY_SIZE, (offset + n) * LC0_POLICY_SIZE),
        wdl: whole.wdl.subarray(3 * offset, 3 * (offset + n)),
        movesLeft: whole.movesLeft!.subarray(offset, offset + n),
      });
      offset += n;
    });
  });

  it('rejects input of the wrong size without breaking later calls', async () => {
    ready();
    await expect(network.run(new Float32Array(LC0_INPUT_SIZE - 1), 1)).rejects.toMatchObject({ code: 'invalid-option' });
    const planes = encode([ChessState.initial()]);
    expectClose(await network.run(planes, 1), await reference.run(planes, 1));
  });

  for (const mode of F16_CASES) {
    it(`stays within the measured ${mode.name} error${mode.keepsTopMoves ? ' and keeps every top move' : ''}`, async () => {
      ready();
      expect(acquired.device.features?.has('shader-f16'), 'this adapter has no shader-f16').toBe(true);
      const f16 = await createWebGpuLc0Network(acquired.device, readAttentionNetwork(weightsBytes), { precision: mode.precision });
      try {
        const states = [
          ...LC0_REFERENCE_POSITIONS.map((p) => ChessState.fromSnapshot({ startFen: p.fen, moves: p.moves })),
          ...randomGamePositions(64, 5),
        ].filter((state) => state.legalMoves().length > 0);
        const planes = encode(states);
        const actual = await f16.run(planes, states.length);
        const expected = await reference.run(planes, states.length);
        expect(maxAbsDiff(actual.policy, expected.policy)).toBeLessThanOrEqual(mode.logit);
        expect(maxAbsDiff(actual.movesLeft!, expected.movesLeft!)).toBeLessThanOrEqual(mode.movesLeft);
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
          expect(Math.max(...a.map((p, j) => Math.abs(p - e[j]!))) * 100, `priors of position ${i}`).toBeLessThanOrEqual(mode.priorPoints);
          if (mode.keepsTopMoves) expect(a.indexOf(Math.max(...a)), `top move of position ${i}`).toBe(e.indexOf(Math.max(...e)));
          const value = (out: Lc0NetworkOutput): number => out.wdl[3 * i]! - out.wdl[3 * i + 2]!;
          expect(Math.abs(value(actual) - value(expected)), `value of position ${i}`).toBeLessThanOrEqual(mode.value);
        });
      } finally {
        await f16.dispose();
      }
    });
  }

  it('refuses f16 on a device without shader-f16', async () => {
    ready();
    // Rejected before the device is used, so a stand-in with only features is enough
    const device = { features: { has: () => false } } as unknown as typeof acquired.device;
    await expect(createWebGpuLc0Network(device, readAttentionNetwork(weightsBytes), { precision: F16 })).rejects.toMatchObject({ code: 'invalid-option' });
  });
});
