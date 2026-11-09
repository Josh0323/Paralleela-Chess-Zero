import { afterEach, describe, expect, it, vi } from 'vitest';

import type { ModelEntry } from '../../src/engine/contract.js';
import { loadModelBytes, sha256Hex } from './model-cache';

const bytes = new TextEncoder().encode('fake model weights');
const model = async (overrides: Partial<ModelEntry> = {}): Promise<ModelEntry> => ({
  id: 'm',
  name: 'Model',
  url: 'http://localhost/models/m.onnx',
  bytes: bytes.length,
  sha256: await sha256Hex(bytes),
  ...overrides,
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('sha256Hex', () => {
  it('matches the standard test vector', async () => {
    expect(await sha256Hex(new TextEncoder().encode('abc'))).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  });
});

describe('loadModelBytes', () => {
  it('downloads, reports progress, and verifies the hash', async () => {
    vi.stubGlobal('fetch', async () => new Response(bytes));
    const progress: number[] = [];
    const loaded = await loadModelBytes(await model(), (done) => progress.push(done));
    expect(loaded.fromCache).toBe(false);
    expect(loaded.bytes).toEqual(bytes);
    expect(progress.at(-1)).toBe(bytes.length);
  });

  it('rejects a file with the wrong hash and hints at fetch-models when the size is off', async () => {
    vi.stubGlobal('fetch', async () => new Response('<!doctype html>'));
    await expect(loadModelBytes(await model(), () => {})).rejects.toThrow(/checksum.*fetch-models/);
  });

  it('reports HTTP errors and network failures', async () => {
    vi.stubGlobal('fetch', async () => new Response('nope', { status: 404 }));
    await expect(loadModelBytes(await model(), () => {})).rejects.toThrow('HTTP 404');
    vi.stubGlobal('fetch', async () => {
      throw new TypeError('Failed to fetch');
    });
    await expect(loadModelBytes(await model(), () => {})).rejects.toThrow('check the connection');
  });
});
