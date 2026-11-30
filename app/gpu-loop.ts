// Dev page (/gpu-loop.html): one search batch with no CPU round trip between our kernels and the network
// Our kernels encode the planes into a GPU buffer, ONNX Runtime reads it and leaves the policy on the GPU, and our
// policy kernel reads that buffer directly; the result is compared with the app's CPU-fed path and both are timed

import * as ort from 'onnxruntime-web';

import { makeMove, moveKey } from '../src/chess/mailbox/movegen.js';
import { positionFromFen } from '../src/chess/mailbox/position.js';
import type { GpuBufferLike, GpuDeviceLike } from '../src/gpu/device.js';
import { MAX_MOVES, MOVE_LIST_WORDS, NONE, POSITION_WORDS, packPosition } from '../src/gpu/chess/layout.js';
import { GpuLc0Codec } from '../src/gpu/chess/lc0.js';
import { GpuChessRules } from '../src/gpu/chess/rules.js';
import {
  ChessState,
  LC0_INPUT_SIZE,
  Lc0Evaluator,
  createOrtNetwork,
  createRng,
  encodeClassical112,
  lc0HistoryFens,
  type MoveId,
} from '../src/index.js';
import { absoluteModelUrl, loadManifest } from './models';

const BATCH = 16;
const ROUNDS = 20;
const out = document.getElementById('out')!;

const PROMOTION_TYPE: Record<string, number> = { n: 2, b: 3, r: 4, q: 5 };
const squareOf = (name: string): number => (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);
const keyOf = (id: MoveId): number => moveKey(squareOf(id.slice(0, 2)), squareOf(id.slice(2, 4)), PROMOTION_TYPE[id.charAt(4)] ?? 0);

// Random games packed as parent-linked chains; the targets are positions spread along them
function positions(): { states: ChessState[]; packed: Uint32Array; targets: Uint32Array } {
  const rng = createRng(565);
  const states: ChessState[] = [];
  const words: number[] = [];
  const record = new Uint32Array(POSITION_WORDS);
  for (const fen of ['rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1']) {
    let state = ChessState.fromFen(fen);
    let position = positionFromFen(state.startFen);
    let parent = NONE;
    let move = NONE;
    for (let ply = 0; ply < 60 && state.status().kind === 'ongoing'; ply++) {
      packPosition(position, record, 0, parent, move);
      parent = states.length;
      states.push(state);
      words.push(...record);
      const ids = state.legalMoveIds();
      const id = ids[Math.floor(rng() * ids.length)]!;
      move = keyOf(id);
      state = state.play(id);
      position = makeMove(position, move);
    }
  }
  const targets = Uint32Array.from({ length: BATCH }, (_, i) => Math.floor((i * states.length) / BATCH));
  return { states, packed: Uint32Array.from(words), targets };
}

async function main(): Promise<Record<string, unknown>> {
  const [model] = await loadManifest();
  const bytes = new Uint8Array(await (await fetch(absoluteModelUrl(model!))).arrayBuffer());
  const gpuSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer' });
  const cpuFedSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
  // After the first WebGPU session exists, this is the device ONNX Runtime computes on
  const device = (await ort.env.webgpu.device) as unknown as GpuDeviceLike;
  const rules = await GpuChessRules.create(device);
  const codec = await GpuLc0Codec.create(rules);

  const { states, packed, targets } = positions();
  const batchStates = Array.from(targets, (t) => states[t]!);
  const count = packed.length / POSITION_WORDS;
  const input = gpuSession.inputNames[0]!;
  const policyName = gpuSession.outputNames.find((n) => n.includes('policy'))!;
  const wdlName = gpuSession.outputNames.find((n) => n.includes('wdl'))!;

  const positionBuffer = rules.upload(packed, 'loop-positions');
  const moveBuffer = rules.createBuffer(count * MOVE_LIST_WORDS * 4, 'loop-moves');
  const targetBuffer = rules.upload(targets, 'loop-targets');
  const planeBuffer = rules.createBuffer(BATCH * LC0_INPUT_SIZE * 4, 'loop-planes');
  const priorBuffer = rules.createBuffer(BATCH * MAX_MOVES * 4, 'loop-priors');

  // Everything between the upload and the final priors readback stays on the GPU
  const gpuStep = async (): Promise<{ priors: Float32Array; wdl: Float32Array }> => {
    await rules.legalMoves(positionBuffer, count, moveBuffer);
    await codec.encode(positionBuffer, targetBuffer, BATCH, planeBuffer);
    const tensor = ort.Tensor.fromGpuBuffer(planeBuffer as unknown as ort.Tensor.GpuBufferType, { dataType: 'float32', dims: [BATCH, 112, 8, 8] });
    const results = await gpuSession.run({ [input]: tensor });
    const policy = results[policyName]!;
    await codec.priors(positionBuffer, moveBuffer, targetBuffer, BATCH, policy.gpuBuffer as unknown as GpuBufferLike, priorBuffer);
    const priors = new Float32Array((await rules.read(priorBuffer, BATCH * MAX_MOVES)).buffer);
    const wdl = (await results[wdlName]!.getData()) as Float32Array;
    for (const tensor of Object.values(results)) tensor.dispose();
    return { priors, wdl };
  };
  const evaluator = new Lc0Evaluator(createOrtNetwork(cpuFedSession, ort.Tensor));
  const cpuStep = () => evaluator.evaluate(batchStates);

  const gpu = await gpuStep();
  const cpu = await cpuStep();
  let priorError = 0;
  let wdlError = 0;
  batchStates.forEach((state, b) => {
    state.legalMoveIds().forEach((id, i) => {
      priorError = Math.max(priorError, Math.abs(gpu.priors[b * MAX_MOVES + i]! - cpu[b]!.priors.get(id)!));
    });
    const { w, d, l } = cpu[b]!.wdl;
    wdlError = Math.max(wdlError, Math.abs(gpu.wdl[3 * b]! - w), Math.abs(gpu.wdl[3 * b + 1]! - d), Math.abs(gpu.wdl[3 * b + 2]! - l));
  });
  // Checking the planes needs a readback that the loop itself never does
  await codec.encode(positionBuffer, targetBuffer, BATCH, planeBuffer);
  const planes = new Float32Array((await rules.read(planeBuffer, BATCH * LC0_INPUT_SIZE)).buffer);
  const planeMismatches = batchStates.filter((state, b) => {
    const expected = encodeClassical112(lc0HistoryFens(state));
    return expected.some((v, i) => v !== planes[b * LC0_INPUT_SIZE + i]);
  }).length;

  const time = async (step: () => Promise<unknown>): Promise<number> => {
    const samples: number[] = [];
    for (let r = 0; r < ROUNDS; r++) {
      const start = performance.now();
      await step();
      samples.push(performance.now() - start);
    }
    return samples.sort((a, b) => a - b)[ROUNDS >> 1]!;
  };
  const gpuMs = await time(gpuStep);
  const cpuMs = await time(cpuStep);

  for (const buffer of [positionBuffer, moveBuffer, targetBuffer, planeBuffer, priorBuffer]) buffer.destroy();
  codec.dispose();
  return {
    ok: planeMismatches === 0 && priorError < 1e-3 && wdlError < 1e-3,
    batch: BATCH,
    planeMismatches,
    maxPriorDifference: priorError,
    maxWdlDifference: wdlError,
    medianMs: { gpuLoop: gpuMs, cpuFed: cpuMs },
  };
}

main().then(
  (result) => {
    out.textContent = JSON.stringify(result, null, 2);
    document.title = result['ok'] ? 'PASS' : 'FAIL';
  },
  (error: unknown) => {
    out.textContent = `error: ${error instanceof Error ? `${error.message}\n${error.stack}` : String(error)}`;
    document.title = 'ERROR';
  },
);
