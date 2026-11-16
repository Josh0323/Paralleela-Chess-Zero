import * as ort from 'onnxruntime-web';
import { Lc0Evaluator, createOrtNetwork, parseLc0Options, type Evaluator, type ModelEntry } from '../../src/index.js';
import type { Device } from '../models';

// The page is cross-origin isolated, so the WASM backend can use threads
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const EXECUTION_PROVIDERS: Record<Device, string> = { cpu: 'wasm', gpu: 'webgpu' };

// Receives the models.json entry and the downloaded bytes, already checked against the entry's sha256
// Throws when the device is unavailable (e.g. no WebGPU adapter), so the caller can fall back to the CPU
export async function createEvaluator(model: ModelEntry, bytes: Uint8Array, device: Device): Promise<Evaluator> {
  const options = parseLc0Options(model.options);
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [EXECUTION_PROVIDERS[device]] });
  return new Lc0Evaluator(createOrtNetwork(session, ort.Tensor), options);
}
