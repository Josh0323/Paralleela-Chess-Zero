import type { ModelEntry } from '../src/engine/contract.js';

/** Where a model's network runs: 'cpu' is ONNX Runtime's WebAssembly backend, 'gpu' its WebGPU backend */
export type Device = 'cpu' | 'gpu';

/** How a model picks its move: 'tree' runs the PUCT search, 'batched' runs it with virtual loss in batches, 'policy' plays the network's highest-prior move with no search. */
export type SearchMode = 'tree' | 'batched' | 'policy';

/** Most leaves per network call in 'batched' mode */
export const BATCH_SIZE = 16;

export interface EngineChoice {
  readonly model: ModelEntry;
  readonly device: Device;
}

// Page-relative manifest URLs would resolve against the worker script inside the worker
export function absoluteModelUrl(model: ModelEntry): string {
  return new URL(model.url, document.baseURI).href;
}

export function engineName(engine: EngineChoice): string {
  return engine.model.name;
}

/** engineId is a models.json id */
export function resolveEngine(engineId: string, models: readonly ModelEntry[], device: Device = 'cpu'): EngineChoice | undefined {
  const model = models.find((entry) => entry.id === engineId);
  return model && { model, device };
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

export function parseManifest(data: unknown): readonly ModelEntry[] {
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
