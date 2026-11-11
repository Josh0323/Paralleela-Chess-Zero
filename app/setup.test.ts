import { afterEach, describe, expect, it, vi } from 'vitest';

import { availableStubs, engineName, parseManifest, resolveEngine } from './models';
import { DEFAULT_SETTINGS, NODES_MAX, NODES_MIN, sanitizeSettings } from './settings';

const entry = { id: 'a', name: 'A', url: 'models/a.onnx', bytes: 10, sha256: 'ab'.repeat(32) };

describe('parseManifest', () => {
  it('accepts valid entries', () => {
    expect(parseManifest({ models: [entry] })).toEqual([entry]);
  });

  it.each([
    ['no models array', {}],
    ['null', null],
    ['duplicate id', { models: [entry, entry] }],
    ['bad hash', { models: [{ ...entry, sha256: 'xyz' }] }],
    ['zero bytes', { models: [{ ...entry, bytes: 0 }] }],
    ['missing url', { models: [{ ...entry, url: undefined }] }],
  ])('rejects %s', (_, data) => {
    expect(() => parseManifest(data)).toThrow();
  });
});

describe('resolveEngine', () => {
  it('finds stubs and models, and rejects unknown ids', () => {
    const models = parseManifest({ models: [entry] });
    expect(resolveEngine('stub:random', models)).toEqual({ kind: 'stub', stub: 'random' });
    expect(resolveEngine('model:a', models)).toEqual({ kind: 'model', model: entry, device: 'cpu' });
    expect(resolveEngine('model:a', models, 'gpu')).toEqual({ kind: 'model', model: entry, device: 'gpu' });
    expect(resolveEngine('model:missing', models)).toBeUndefined();
    expect(resolveEngine('nonsense', models)).toBeUndefined();
  });
});

describe('CPU PUCT engine selection', () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it('keeps the random stub as the default and first engine', () => {
    expect(DEFAULT_SETTINGS.engineId).toBe('stub:random');
    expect(availableStubs()[0]!.id).toBe('random');
  });

  it('is an opt-in choice in development builds', () => {
    vi.stubEnv('DEV', true);
    expect(availableStubs().map((stub) => stub.id)).toEqual(['random', 'slow', 'stubborn', 'crash', 'puct']);
    expect(resolveEngine('stub:puct', [])).toEqual({ kind: 'stub', stub: 'puct' });
    expect(engineName({ kind: 'stub', stub: 'puct' })).toBe('CPU PUCT (uniform evaluator)');
  });

  it('is hidden from production builds, like the other dev-only engines', () => {
    vi.stubEnv('DEV', false);
    expect(availableStubs().map((stub) => stub.id)).toEqual(['random']);
    expect(resolveEngine('stub:puct', [])).toBeUndefined();
  });
});

describe('sanitizeSettings', () => {
  it('falls back to defaults for garbage', () => {
    expect(sanitizeSettings('garbage')).toEqual(DEFAULT_SETTINGS);
    expect(sanitizeSettings({ side: 'x', nodes: 'many' })).toEqual(DEFAULT_SETTINGS);
  });

  it('clamps and rounds nodes', () => {
    expect(sanitizeSettings({ nodes: 10_000 }).nodes).toBe(NODES_MAX);
    expect(sanitizeSettings({ nodes: -5 }).nodes).toBe(NODES_MIN);
    expect(sanitizeSettings({ nodes: 12.6 }).nodes).toBe(13);
    expect(sanitizeSettings({ side: 'engine' }).side).toBe('engine');
    expect(sanitizeSettings({ device: 'gpu' }).device).toBe('gpu');
    expect(sanitizeSettings({ device: 'tpu' }).device).toBe('cpu');
  });
});
