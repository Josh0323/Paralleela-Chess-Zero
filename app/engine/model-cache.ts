import type { ModelEntry } from '../../src/engine/contract.js';

// Bump the version to drop every cached model after a format change
const MODEL_CACHE = 'pcz-models-v1';

export interface LoadedModel {
  readonly bytes: Uint8Array<ArrayBuffer>;
  readonly fromCache: boolean;
}

// model.url must be absolute: it is both the download URL and the cache key
export async function loadModelBytes(model: ModelEntry, onProgress: (loaded: number, total: number) => void): Promise<LoadedModel> {
  const cache = await openCache();
  const cached = await cache?.match(model.url);
  if (cached) {
    const bytes = new Uint8Array(await cached.arrayBuffer());
    if ((await sha256Hex(bytes)) === model.sha256) return { bytes, fromCache: true };
    await cache?.delete(model.url);
  }

  let response: Response;
  try {
    response = await fetch(model.url);
  } catch {
    throw new Error(`Could not download ${model.name}; check the connection`);
  }
  if (!response.ok) {
    throw new Error(`Download failed: HTTP ${response.status} for ${model.url}`);
  }
  const bytes = await readWithProgress(response, model.bytes, onProgress);
  const hash = await sha256Hex(bytes);
  if (hash !== model.sha256) {
    const hint = bytes.length === model.bytes ? '' : '. Is the file missing? See Quick start in the README';
    throw new Error(
      `${model.name} failed its checksum (${bytes.length} bytes, sha256 ${hash.slice(0, 12)}…, expected ${model.sha256.slice(0, 12)}…)${hint}`,
    );
  }
  try {
    await cache?.put(model.url, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } }));
  } catch {
    // Out of quota: the model still works, it just will not be cached
  }
  return { bytes, fromCache: false };
}

export async function isModelCached(url: string): Promise<boolean> {
  return (await (await openCache())?.match(url)) !== undefined;
}

export async function clearModelCache(): Promise<void> {
  if (typeof caches !== 'undefined') await caches.delete(MODEL_CACHE);
}

export async function sha256Hex(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  if (!globalThis.crypto?.subtle) {
    throw new Error('Checking model files needs a secure context (https or localhost)');
  }
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function openCache(): Promise<Cache | null> {
  try {
    return typeof caches === 'undefined' ? null : await caches.open(MODEL_CACHE);
  } catch {
    return null;
  }
}

async function readWithProgress(
  response: Response,
  expectedBytes: number,
  onProgress: (loaded: number, total: number) => void,
): Promise<Uint8Array<ArrayBuffer>> {
  const total = Number(response.headers.get('Content-Length')) || expectedBytes;
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    onProgress(bytes.length, bytes.length);
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}
