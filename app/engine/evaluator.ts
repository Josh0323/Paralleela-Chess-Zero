import * as ort from 'onnxruntime-web';
import { Lc0Evaluator, createOrtNetwork, parseLc0Options, type ChessState, type Evaluator, type Lc0Network, type ModelEntry } from '../../src/index.js';
import { readAttentionNetwork } from '../../src/engine/lc0/attention-weights.js';
import { acquireDevice, type GpuLike } from '../../src/gpu/device.js';
import { F16_MIXED, F32 } from '../../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network } from '../../src/gpu/lc0/network.js';
import type { ResidentNetwork } from '../../src/gpu/pmcts-search.js';
import type { Device } from '../models';

// The page is cross-origin isolated, so the WASM backend can use threads
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const EXECUTION_PROVIDERS: Record<'cpu' | 'webgpu', string> = { cpu: 'wasm', webgpu: 'webgpu' };

/** An evaluator, plus the network GpuPmcts can feed on the GPU when there is one */
export type EngineEvaluator = Evaluator<ChessState> & { readonly resident?: ResidentNetwork };

// bytes are already checked against the entry's sha256; throws when device is unavailable
export async function createEvaluator(model: ModelEntry, bytes: Uint8Array, device: Device, log: (message: string) => void = () => {}): Promise<EngineEvaluator> {
  const options = parseLc0Options(model.options);
  if (device === 'kernels') {
    const { network, resident, precision } = await createKernelNetwork(bytes);
    log(`Network runs on the custom WebGPU kernels (${precision})`);
    return Object.assign(new Lc0Evaluator(network, options), {
      resident: { ...resident, policyTemperature: options.policyTemperature },
    });
  }
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [EXECUTION_PROVIDERS[device]] });
  return new Lc0Evaluator(createOrtNetwork(session, ort.Tensor), options);
}

// f16 keeps every top move on the reference positions at about half f32's memory traffic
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
