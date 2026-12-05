import { describe, expect, it } from 'vitest';

import { readAttentionNetwork } from '../src/engine/lc0/attention-weights.js';
import {
  ChessState,
  LC0_INPUT_SIZE,
  LC0_POLICY_MOVES,
  LC0_POLICY_SIZE,
  Lc0Evaluator,
  createOrtNetwork,
  encodeClassical112,
  lc0PolicyIndex,
  positionFens,
  type Lc0Network,
  type OrtSessionLike,
  type OrtTensorConstructor,
} from '../src/index.js';
import { LC0_REFERENCE_POSITIONS, type Lc0ReferencePosition } from './fixtures/lc0-reference.js';
import { START } from './helpers.js';

const encode = (state: ChessState) => encodeClassical112(positionFens(state));
const squaresOf = (planes: Float32Array, plane: number) =>
  Array.from(planes.subarray(plane * 64, (plane + 1) * 64)).flatMap((value, square) => (value === 0 ? [] : [square]));
const RANK_2 = [8, 9, 10, 11, 12, 13, 14, 15];
const CASTLING = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');

describe('encoding', () => {
  it('encodes the start position with our pawns on rank 2', () => {
    const planes = encode(START);
    expect(planes).toHaveLength(LC0_INPUT_SIZE);
    expect(squaresOf(planes, 0)).toEqual(RANK_2);
    expect(squaresOf(planes, 5)).toEqual([4]);
  });

  it('mirrors the board for black, so the side to move is always "ours"', () => {
    const planes = encode(START.play('e2e4'));
    expect(squaresOf(planes, 0)).toEqual(RANK_2);
    expect(squaresOf(planes, 6)).toContain(36);
    expect(squaresOf(planes, 13 + 6)).toContain(52);
  });

  it('maps castling to the king taking its own rook, mirrored for black', () => {
    const index = (state: ChessState, id: string) => lc0PolicyIndex(state.findLegalMove(id)!, state.sideToMove);
    expect(index(CASTLING, 'e1g1')).toBe(LC0_POLICY_MOVES.indexOf('e1h1'));
    expect(index(CASTLING, 'e1c1')).toBe(LC0_POLICY_MOVES.indexOf('e1a1'));
    expect(index(CASTLING.play('a1b1'), 'e8g8')).toBe(LC0_POLICY_MOVES.indexOf('e1h1'));
  });
});

function fakeNetwork(logitOf: (index: number) => number, wdl: readonly number[] = [0.5, 0.3, 0.2]) {
  const calls: number[] = [];
  const network: Lc0Network = {
    async run(_planes, batch) {
      calls.push(batch);
      const policy = new Float32Array(batch * LC0_POLICY_SIZE).map((_, i) => logitOf(i % LC0_POLICY_SIZE));
      return { policy, wdl: new Float32Array(Array.from({ length: batch }, () => wdl).flat()) };
    },
  };
  return { network, calls };
}

describe('Lc0Evaluator', () => {
  it('returns priors over exactly the legal moves, summing to 1, with the network WDL', async () => {
    const [evaluation] = await new Lc0Evaluator(fakeNetwork((i) => Math.sin(i)).network).evaluate([CASTLING]);
    expect([...evaluation!.priors.keys()].sort()).toEqual([...CASTLING.legalMoveIds()].sort());
    expect([...evaluation!.priors.values()].reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 12);
    expect(evaluation!.wdl.w).toBeCloseTo(0.5, 6);
    expect(evaluation!.wdl.l).toBeCloseTo(0.2, 6);
  });

  it('evaluates a batch in one network call, in order', async () => {
    const { network, calls } = fakeNetwork(() => 0);
    const evaluations = await new Lc0Evaluator(network).evaluate([START, CASTLING]);
    expect(calls).toEqual([2]);
    expect(evaluations.map((e) => e.priors.size)).toEqual([20, CASTLING.legalMoveIds().length]);
  });

  it('rejects non-finite network output', async () => {
    await expect(new Lc0Evaluator(fakeNetwork(() => NaN).network).evaluate([CASTLING])).rejects.toThrow();
    await expect(new Lc0Evaluator(fakeNetwork(() => 0, [NaN, 0, 1]).network).evaluate([CASTLING])).rejects.toThrow();
  });
});

// The real network checks need app/public/models/t1-256x10.onnx (npm run fetch-models); they skip without it
interface NodeModules {
  existsSync(path: string): boolean;
  readFileSync(path: string): Uint8Array;
  fileURLToPath(url: URL): string;
}
const fs = (await import('node:' + 'fs')) as NodeModules;
const { fileURLToPath } = (await import('node:' + 'url')) as NodeModules;
const MODEL_PATH = fileURLToPath(new URL('../app/public/models/t1-256x10.onnx', import.meta.url));
const hasModel = fs.existsSync(MODEL_PATH);
// onnxruntime-node's typings need Node's Buffer, which tsconfig leaves out, so it is typed structurally
const ort = (await import('onnxruntime-' + 'node')) as {
  InferenceSession: { create(path: string): Promise<OrtSessionLike> };
  Tensor: OrtTensorConstructor;
};

// lc0's FastExp softmax and 16-bit prior storage, so printed lc0 priors compare exactly
function lc0Priors(logits: Float32Array, indices: readonly number[]): number[] {
  const f32 = new Float32Array(1);
  const i32 = new Int32Array(f32.buffer);
  const u32 = new Uint32Array(f32.buffer);
  const fastExp = (x: number) => {
    const a = Math.fround(1.44269504 * x);
    if (a < -126) return 0;
    const exponent = a < 0 ? Math.trunc(a - 1) : Math.trunc(a);
    const fraction = Math.fround(a - exponent);
    f32[0] = 1 + fraction * (0.6602339 + 0.33976606 * fraction);
    i32[0] = i32[0]! + (exponent << 23);
    return f32[0]!;
  };
  const pack = (p: number) => {
    f32[0] = p;
    const t = i32[0]! + ((1 << 11) - (3 << 28));
    u32[0] = (((t < 0 ? 0 : (t >>> 12) & 0xffff) << 12) | (3 << 28)) >>> 0;
    return f32[0]!;
  };
  const xs = indices.map((index) => logits[index]!);
  const max = Math.max(...xs);
  const weights = xs.map((x) => fastExp(x - max));
  const sum = weights.reduce((total, w) => total + w, 0);
  return weights.map((w) => pack(w / sum));
}

describe.skipIf(!hasModel)('the T1 network against lc0', async () => {
  const network = hasModel ? createOrtNetwork(await ort.InferenceSession.create(MODEL_PATH), ort.Tensor) : undefined;
  const stateOf = (p: Lc0ReferencePosition) => ChessState.fromSnapshot({ startFen: p.fen, moves: p.moves });

  // lc0 prints percent to 0.01 and the value to 1e-5; the margins add float32 differences between lc0's BLAS and ONNX Runtime
  it.each(LC0_REFERENCE_POSITIONS.map((p) => [p.name, p] as const))('%s', async (_name, position) => {
    const state = stateOf(position);
    const output = await network!.run(encode(state), 1);
    const indices = state.legalMoves().map((move) => lc0PolicyIndex(move, state.sideToMove));
    const priors = new Map(lc0Priors(output.policy, indices).map((p, i) => [indices[i]!, p]));
    const error = Math.max(...position.policy.map((entry) => Math.abs(100 * priors.get(entry.index)! - entry.percent)));
    if (position.knownDifference !== undefined) {
      expect(error).toBeGreaterThan(1);
      return;
    }
    const [w, d, l] = output.wdl;
    expect(error).toBeLessThanOrEqual(0.006);
    expect(Math.abs(w! - l! - position.value)).toBeLessThanOrEqual(3e-5);
    expect(Math.abs(d! - position.draw)).toBeLessThanOrEqual(0.005);
    expect(Math.abs(output.movesLeft![0]! - position.movesLeft)).toBeLessThanOrEqual(0.06);
  });

  it('gives the evaluator the same priors in a batch as alone', async () => {
    const states = LC0_REFERENCE_POSITIONS.filter((p) => p.knownDifference === undefined).map(stateOf);
    const evaluator = new Lc0Evaluator(network!);
    const batched = await evaluator.evaluate(states);
    for (const [i, state] of states.entries()) {
      const [single] = await evaluator.evaluate([state]);
      for (const id of state.legalMoveIds()) expect(batched[i]!.priors.get(id)).toBeCloseTo(single!.priors.get(id)!, 5);
    }
  });

  it('reads the T1 256x10 weights for the WebGPU network', () => {
    const w = readAttentionNetwork(fs.readFileSync(MODEL_PATH));
    expect({ embedding: w.embedding, heads: w.heads, encoders: w.encoders.length, policyMoves: w.policy.mapping.length }).toEqual({
      embedding: 256,
      heads: 8,
      encoders: 10,
      policyMoves: 1858,
    });
  });
});
