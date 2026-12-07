import type { ModelEntry } from '../src/engine/contract.js';

/** Where the network runs: 'cpu' is ONNX Runtime's WebAssembly backend, 'webgpu' its WebGPU backend, 'kernels' our own WebGPU kernels */
export const DEVICES = { cpu: 'ONNX Runtime CPU', webgpu: 'ONNX Runtime GPU', kernels: 'Kernels' } as const;
export type Device = keyof typeof DEVICES;

/** 'mcts' is PUCT with a CPU tree; 'pmcts' keeps its tree on the GPU and forces GPU_TREE_COMPUTE */
export const SEARCH_MODES = { mcts: 'MCTS', pmcts: 'PMCTS' } as const;
export type SearchMode = keyof typeof SEARCH_MODES;

export const TREES = { cpu: 'CPU', gpu: 'GPU' } as const;
export type Tree = keyof typeof TREES;

export const treeOf = (search: SearchMode): Tree => (search === 'pmcts' ? 'gpu' : 'cpu');
export const searchOf = (tree: Tree): SearchMode => (tree === 'gpu' ? 'pmcts' : 'mcts');

export const COMPUTE_LABELS = { 'ort-cpu': 'ONNX Runtime CPU', 'ort-gpu': 'ONNX Runtime GPU', kernels: 'Kernels' } as const;
export type ComputeId = keyof typeof COMPUTE_LABELS;
export const COMPUTE_DEVICE: Readonly<Record<ComputeId, Device>> = { 'ort-cpu': 'cpu', 'ort-gpu': 'webgpu', kernels: 'kernels' };

export const computeIdFor = (device: Device): ComputeId => (device === 'cpu' ? 'ort-cpu' : device === 'webgpu' ? 'ort-gpu' : 'kernels');

// Compute choices under a CPU tree
export const COMPUTES: readonly ComputeId[] = ['ort-cpu', 'ort-gpu', 'kernels'];

// The one compute with a GPU-resident network, which a GPU tree requires
export const GPU_TREE_COMPUTE: ComputeId = 'kernels';

export interface EngineChoice {
  readonly model: ModelEntry;
  readonly device: Device;
}

// Page-relative manifest URLs would resolve against the worker script inside the worker
export function absoluteModelUrl(model: ModelEntry): string {
  return new URL(model.url, document.baseURI).href;
}

export async function loadManifest(): Promise<readonly ModelEntry[]> {
  const response = await fetch(`${import.meta.env.BASE_URL}models.json`, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`models.json: HTTP ${response.status}`);
  }
  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new Error('models.json is not valid JSON');
  }
  return parseManifest(data);
}

function parseManifest(data: unknown): readonly ModelEntry[] {
  const models = (data as { models?: unknown } | null)?.models;
  if (!Array.isArray(models)) {
    throw new Error('models.json must contain a "models" array');
  }
  const seen = new Set<string>();
  return models.map((entry: unknown, i) => {
    const raw = (entry ?? {}) as Record<string, unknown>;
    const { id, name, url, bytes, sha256, options } = raw;
    if (typeof id !== 'string' || id === '' || seen.has(id)) throw new Error(`models[${i}]: missing or duplicate id`);
    if (typeof name !== 'string' || typeof url !== 'string') throw new Error(`models[${i}] (${id}): name and url must be strings`);
    if (typeof bytes !== 'number' || !(bytes > 0)) throw new Error(`models[${i}] (${id}): bytes must be a positive number`);
    if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(sha256)) throw new Error(`models[${i}] (${id}): sha256 must be 64 lowercase hex digits`);
    seen.add(id);
    const model: ModelEntry = { id, name, url, bytes, sha256 };
    return typeof options === 'object' && options !== null ? { ...model, options: options as Record<string, unknown> } : model;
  });
}
