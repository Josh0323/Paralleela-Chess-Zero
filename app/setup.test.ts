import { describe, expect, it } from 'vitest';

import { engineName, parseManifest, resolveEngine } from './models';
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
  it('finds models by id with the chosen device, and rejects unknown ids', () => {
    const models = parseManifest({ models: [entry] });
    expect(resolveEngine('a', models)).toEqual({ model: entry, device: 'cpu' });
    expect(resolveEngine('a', models, 'gpu')).toEqual({ model: entry, device: 'gpu' });
    expect(engineName({ model: entry, device: 'cpu' })).toBe('A');
    expect(resolveEngine('missing', models)).toBeUndefined();
    expect(resolveEngine('', models)).toBeUndefined();
  });
});

describe('sanitizeSettings', () => {
  it('falls back to defaults for garbage', () => {
    expect(sanitizeSettings('garbage')).toEqual(DEFAULT_SETTINGS);
    expect(sanitizeSettings({ side: 'x', nodes: 'many' })).toEqual(DEFAULT_SETTINGS);
  });

  it('clamps and rounds nodes', () => {
    expect(sanitizeSettings({ nodes: NODES_MAX + 1 }).nodes).toBe(NODES_MAX);
    expect(sanitizeSettings({ nodes: -5 }).nodes).toBe(NODES_MIN);
    expect(sanitizeSettings({ nodes: 12.6 }).nodes).toBe(13);
    expect(sanitizeSettings({ side: 'engine' }).side).toBe('engine');
    expect(sanitizeSettings({ device: 'gpu' }).device).toBe('gpu');
    expect(sanitizeSettings({ device: 'tpu' }).device).toBe('cpu');
    expect(sanitizeSettings({ search: 'policy' }).search).toBe('policy');
    expect(sanitizeSettings({ search: 'alphabeta' }).search).toBe('tree');
  });
});
