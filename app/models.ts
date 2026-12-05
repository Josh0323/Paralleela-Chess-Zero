import type { ModelEntry } from '../src/engine/contract.js';

/** Where the network runs: 'cpu' is ONNX Runtime's WebAssembly backend; 'gpu' our WebGPU kernels, else ONNX Runtime's WebGPU backend */
export const DEVICES = { cpu: 'CPU (WebAssembly)', gpu: 'GPU (WebGPU)' } as const;
export type Device = keyof typeof DEVICES;

/**
 * How a model picks its move: 'mcts' runs the PUCT search (batch size is a separate setting; 1 is serial), 'pmcts' runs PMCTS v4
 * (all on the GPU with the custom kernels, else on the CPU).
 */
export const SEARCH_MODES = { mcts: 'MCTS', pmcts: 'PMCTS' } as const;
export type SearchMode = keyof typeof SEARCH_MODES;

export const GAMES = { chess: 'Chess', connect4: 'Connect 4' } as const;
export type Game = keyof typeof GAMES;

/** A models.json entry; game says which game the network plays, chess when the entry leaves it out */
export type AppModel = ModelEntry & { readonly game: Game };

export interface EngineChoice {
  readonly model: AppModel;
  readonly device: Device;
}

// Page-relative manifest URLs would resolve against the worker script inside the worker
export function absoluteModelUrl(model: ModelEntry): string {
  return new URL(model.url, document.baseURI).href;
}

/** engineId is a models.json id */
export function resolveEngine(engineId: string, models: readonly AppModel[], device: Device = 'cpu'): EngineChoice | undefined {
  const model = models.find((entry) => entry.id === engineId);
  return model && { model, device };
}

export async function loadManifest(): Promise<readonly AppModel[]> {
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

function parseManifest(data: unknown): readonly AppModel[] {
  const models = (data as { models?: unknown } | null)?.models;
  if (!Array.isArray(models)) {
    throw new Error('models.json must contain a "models" array');
  }
  const seen = new Set<string>();
  return models.map((entry: unknown, i) => {
    const raw = (entry ?? {}) as Record<string, unknown>;
    const { id, name, url, bytes, sha256, options, game = 'chess' } = raw;
    if (typeof id !== 'string' || id === '' || seen.has(id)) throw new Error(`models[${i}]: missing or duplicate id`);
    if (typeof name !== 'string' || typeof url !== 'string') throw new Error(`models[${i}] (${id}): name and url must be strings`);
    if (typeof bytes !== 'number' || !(bytes > 0)) throw new Error(`models[${i}] (${id}): bytes must be a positive number`);
    if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(sha256)) throw new Error(`models[${i}] (${id}): sha256 must be 64 lowercase hex digits`);
    if (typeof game !== 'string' || !Object.hasOwn(GAMES, game)) throw new Error(`models[${i}] (${id}): game must be one of ${Object.keys(GAMES).join(', ')}`);
    seen.add(id);
    const model: AppModel = { id, name, url, bytes, sha256, game: game as Game };
    return typeof options === 'object' && options !== null ? { ...model, options: options as Record<string, unknown> } : model;
  });
}
