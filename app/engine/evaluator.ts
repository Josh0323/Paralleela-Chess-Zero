import * as ort from 'onnxruntime-web';
import {
  CONNECT4_SHAPE,
  Connect4Evaluator,
  Lc0Evaluator,
  createOrtNetwork,
  parseLc0Options,
  type ChessState,
  type Connect4State,
  type Evaluator,
  type Lc0Network,
} from '../../src/index.js';
import type { GameState } from '../../src/engine/game.js';
import { readAttentionNetwork } from '../../src/engine/lc0/attention-weights.js';
import { acquireDevice, type GpuBufferLike, type GpuDeviceLike, type GpuLike } from '../../src/gpu/device.js';
import { F16_MIXED, F32 } from '../../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network } from '../../src/gpu/lc0/network.js';
import type { GpuPmctsNetwork } from '../../src/gpu/pmcts/search.js';
import type { ResidentNetwork } from '../../src/gpu/pmcts-search.js';
import type { AppModel, Device } from '../models';
import { errorMessage } from './host';

// The page is cross-origin isolated, so the WASM backend can use threads
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const EXECUTION_PROVIDERS: Record<Device, string> = { cpu: 'wasm', gpu: 'webgpu' };

/** An evaluator, plus the network GpuPmcts can feed on the GPU when there is one */
export type EngineEvaluator<S extends GameState> = Evaluator<S> & { readonly resident?: ResidentNetwork };

export type LoadedEvaluator =
  | { readonly game: 'chess'; readonly evaluator: EngineEvaluator<ChessState> }
  | { readonly game: 'connect4'; readonly evaluator: EngineEvaluator<Connect4State> };

// Receives the models.json entry and the downloaded bytes, already checked against the entry's sha256
// Throws when the device is unavailable (e.g. no WebGPU adapter), so the caller can fall back to the CPU
export async function createEvaluator(model: AppModel, bytes: Uint8Array, device: Device, log: (message: string) => void = () => {}): Promise<LoadedEvaluator> {
  if (model.game === 'connect4') return { game: 'connect4', evaluator: await createConnect4Evaluator(bytes, device) };
  return { game: 'chess', evaluator: await createChessEvaluator(model, bytes, device, log) };
}

// On the GPU, a second session leaves its outputs on ONNX Runtime's WebGPU device, where GpuPmcts runs too
async function createConnect4Evaluator(bytes: Uint8Array, device: Device): Promise<EngineEvaluator<Connect4State>> {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [EXECUTION_PROVIDERS[device]] });
  const network = createOrtNetwork(session, ort.Tensor, CONNECT4_SHAPE);
  if (device === 'cpu') return new Connect4Evaluator(network);
  const residentSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer' });
  const resident = createOrtResidentNetwork(residentSession);
  const evaluator = new Connect4Evaluator({
    run: (planes, batch) => network.run(planes, batch),
    async dispose() {
      resident.dispose?.();
      await network.dispose?.();
      await residentSession.release();
    },
  });
  const gpuDevice = (await ort.env.webgpu.device) as unknown as GpuDeviceLike;
  return Object.assign(evaluator, { resident: { device: gpuDevice, network: resident, policyTemperature: 1 } });
}

// Reads GpuPmcts's planes in place; a run's outputs stay alive until the next run, after GpuPmcts has queued its reads of them
function createOrtResidentNetwork(session: ort.InferenceSession): GpuPmctsNetwork {
  const input = session.inputNames[0]!;
  const policyName = session.outputNames.find((name) => name.includes('policy'))!;
  const wdlName = session.outputNames.find((name) => name.includes('wdl'))!;
  let outputs: ort.Tensor[] = [];
  const release = () => {
    for (const tensor of outputs) tensor.dispose();
    outputs = [];
  };
  return {
    async run(planes, batch) {
      release();
      const dims = [batch, ...CONNECT4_SHAPE.input];
      const tensor = ort.Tensor.fromGpuBuffer(planes as unknown as ort.Tensor.GpuBufferType, { dataType: 'float32', dims });
      const results = await session.run({ [input]: tensor });
      outputs = Object.values(results);
      const buffer = (name: string) => results[name]!.gpuBuffer as unknown as GpuBufferLike;
      return { policy: buffer(policyName), wdl: buffer(wdlName) };
    },
    dispose: release,
  };
}

// On the GPU, the hand-written WebGPU kernels (src/gpu/lc0) run the network; if they cannot (no WebGPU, or not an attention-body
// network), ONNX Runtime's WebGPU backend does
async function createChessEvaluator(model: AppModel, bytes: Uint8Array, device: Device, log: (message: string) => void): Promise<EngineEvaluator<ChessState>> {
  const options = parseLc0Options(model.options);
  if (device === 'gpu') {
    try {
      const { network, resident, precision } = await createKernelNetwork(bytes);
      log(`Network runs on the custom WebGPU kernels (${precision})`);
      return Object.assign(new Lc0Evaluator(network, options), {
        resident: { ...resident, policyTemperature: options.policyTemperature },
      });
    } catch (error) {
      log(`Custom WebGPU kernels failed (${errorMessage(error)}), using ONNX Runtime's WebGPU backend`);
    }
  }
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [EXECUTION_PROVIDERS[device]] });
  return new Lc0Evaluator(createOrtNetwork(session, ort.Tensor), options);
}

// f16 storage with f32 sums across matmul K tiles keeps every top move on the reference positions (test/gpu/lc0.gpu-test.ts)
// at about half f32's memory traffic; without 'shader-f16' the kernels run in f32
// The network gets its own device and destroys it on dispose
async function createKernelNetwork(bytes: Uint8Array): Promise<{ network: Lc0Network; resident: Omit<ResidentNetwork, 'policyTemperature'>; precision: string }> {
  const weights = readAttentionNetwork(bytes);
  const gpu = (navigator as Navigator & { gpu?: GpuLike }).gpu as GpuLike;
  const { device } = await acquireDevice(gpu, { powerPreference: 'high-performance', optionalFeatures: ['shader-f16'] });
  try {
    const f16 = device.features?.has('shader-f16') === true;
    const network = await createWebGpuLc0Network(device, weights, { precision: f16 ? F16_MIXED : F32 });
    return {
      network: {
        run: (planes, batch) => network.run(planes, batch),
        async dispose() {
          await network.dispose();
          device.destroy();
        },
      },
      resident: { device, network: { run: (planes, batch) => network.runResident(planes, batch) } },
      precision: f16 ? 'f16, mixed accumulation' : 'f32, no shader-f16 on this GPU',
    };
  } catch (error) {
    device.destroy();
    throw error;
  }
}
