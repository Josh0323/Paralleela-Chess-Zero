import type { ModelEntry } from '../src/engine/contract.js';

// 'puct' is the real serial CPU PUCT search on the placeholder UniformEvaluator, not a stub; it shares the stub path so it needs no model
export type StubId = 'random' | 'slow' | 'stubborn' | 'crash' | 'puct';

export interface StubOption {
  readonly id: StubId;
  readonly label: string;
  readonly devOnly: boolean;
}

export const STUBS: readonly StubOption[] = [
  { id: 'random', label: 'Stub: random mover', devOnly: false },
  { id: 'slow', label: 'Stub: random, thinks 5 s', devOnly: true },
  { id: 'stubborn', label: 'Stub: ignores stop, thinks 10 s', devOnly: true },
  { id: 'crash', label: 'Stub: crashes on every search', devOnly: true },
  // Opt-in and dev-only until reviewed; the default engine stays stub:random
  { id: 'puct', label: 'CPU PUCT (uniform evaluator)', devOnly: true },
];

/** Where a model's network runs: 'cpu' is ONNX Runtime's WebAssembly backend, 'gpu' its WebGPU backend */
export type Device = 'cpu' | 'gpu';

export type EngineChoice =
  | { readonly kind: 'stub'; readonly stub: StubId }
  | { readonly kind: 'model'; readonly model: ModelEntry; readonly device: Device };

// Page-relative manifest URLs would resolve against the worker script inside the worker
export function absoluteModelUrl(model: ModelEntry): string {
  return new URL(model.url, document.baseURI).href;
}

export function engineName(engine: EngineChoice): string {
  if (engine.kind === 'model') return engine.model.name;
  return STUBS.find((stub) => stub.id === engine.stub)?.label ?? engine.stub;
}

export function availableStubs(): readonly StubOption[] {
  return STUBS.filter((stub) => !stub.devOnly || import.meta.env.DEV);
}

export function resolveEngine(engineId: string, models: readonly ModelEntry[], device: Device = 'cpu'): EngineChoice | undefined {
  const [kind, id] = engineId.split(/:(.*)/s);
  if (kind === 'stub') {
    const stub = availableStubs().find((option) => option.id === id);
    return stub && { kind: 'stub', stub: stub.id };
  }
  if (kind === 'model') {
    const model = models.find((entry) => entry.id === id);
    return model && { kind: 'model', model, device };
  }
  return undefined;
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
