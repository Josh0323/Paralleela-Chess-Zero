/**
 * Host-side unit tests for P3 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3.2, §5) against the recording mock in test/helpers/mock-gpu.ts
 *
 * These test buffer lifecycles, usages, bindings, dispatch shape, preconditions, error scopes, device loss and readback failures
 * The mock does not run the kernel, so nothing here is evidence of CPU/GPU selection parity (that is P4)
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT } from '../../src/index.js';
import {
  BUFFER_USAGE,
  SOFTWARE_ADAPTER_PATTERN,
  acquireSelectionDevice,
  checkDeviceLimits,
  withErrorScopes,
  type GpuAdapterLike,
  type GpuDeviceLike,
  type GpuLike,
  type GpuLimitsLike,
} from '../../src/gpu/device.js';
import { GpuSelectionError } from '../../src/gpu/errors.js';
import { NONE } from '../../src/gpu/layout.js';
import { GpuSelector, MAX_REQUESTS_PER_DISPATCH, decodeResults, dispatchGrid, encodeParams } from '../../src/gpu/select.js';
import { SELECT_BINDINGS, SELECT_WGSL } from '../../src/gpu/select.wgsl.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { IMMUTABLE_USAGE, uploadSelectionTables, uploadSnapshot } from '../../src/gpu/upload.js';
import { allStructuralStrings, edgeOf, expanded, terminal } from '../helpers/gpu.js';
import { DEFAULT_LIMITS, MockBuffer, MockDevice } from '../helpers/mock-gpu.js';

async function expectGpuReject(promise: Promise<unknown>, code: string): Promise<GpuSelectionError> {
  let caught: unknown;
  try {
    await promise;
  } catch (error) {
    caught = error;
  }
  expect(caught, `expected GpuSelectionError '${code}'`).toBeInstanceOf(GpuSelectionError);
  expect((caught as GpuSelectionError).code).toBe(code);
  return caught as GpuSelectionError;
}

const TREE = serializeTree(expanded([edgeOf('e2e4', 0.5, 3, 1.5), edgeOf('d2d4', 0.3, 1, 0.5), edgeOf('c2c4', 0.2)]));
const TABLES = buildSelectionTables({ exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0.1 }, TREE.maxVisitSum + 1);

async function setup(limits: GpuLimitsLike = DEFAULT_LIMITS) {
  const mock = new MockDevice(limits);
  const device = mock.asDevice();
  const snapshot = await uploadSnapshot(device, TREE);
  const tables = await uploadSelectionTables(device, TABLES);
  const selector = await GpuSelector.create(device);
  return { mock, device, snapshot, tables, selector };
}

const transient = (mock: MockDevice) => [...mock.liveBuffers].filter((b) => !/^pcz-(nodes|edges|tables)$/.test(b.label));

describe('dispatch grid (§5)', () => {
  it.each([
    [1, 65535, 1, 1],
    [65535, 65535, 65535, 1],
    [65536, 65535, 65535, 2],
    [200000, 65535, 65535, 4],
    [10, 4, 4, 3],
    [16, 4, 4, 4],
  ])('%i requests with %i per dimension → %i × %i', (count, max, width, height) => {
    expect(dispatchGrid(count, max)).toEqual({ gridWidth: width, gridHeight: height });
    expect(width * height).toBeGreaterThanOrEqual(count);
    expect(width * (height - 1)).toBeLessThan(count);
  });

  it('refuses a grid beyond maxComputeWorkgroupsPerDimension in y', () => {
    expect(() => dispatchGrid(17, 4)).toThrow(GpuSelectionError);
    expect(MAX_REQUESTS_PER_DISPATCH).toBe(2 ** 22);
  });
});

describe('Params and SelectResult byte layouts (§3.1)', () => {
  it('encodes Params little-endian with unvisitedValue as f32 at byte 16', () => {
    const bytes = encodeParams(5, { length: 9, unvisitedValue32: Math.fround(0.1) }, 3, 3, 7);
    const v = new DataView(bytes.buffer);
    expect(bytes.byteLength).toBe(32);
    expect([v.getUint32(0, true), v.getUint32(4, true), v.getUint32(8, true), v.getUint32(12, true), v.getUint32(20, true)]).toEqual([5, 9, 3, 3, 7]);
    expect(v.getFloat32(16, true)).toBe(Math.fround(0.1));
    expect([v.getUint32(24, true), v.getUint32(28, true)]).toEqual([0, 0]);
  });

  it('decodes SelectResult records in order and rejects a short readback', () => {
    const buf = new ArrayBuffer(64);
    const v = new DataView(buf);
    [0, 1, 1, 2, 4, 800].forEach((w, k) => v.setUint32(4 * k, w, true));
    [2, NONE, NONE, NONE, 0, NONE].forEach((w, k) => v.setUint32(32 + 4 * k, w, true));
    expect(decodeResults(buf, 2)).toEqual([
      { status: 0, localIndex: 1, edgeSlot: 1, child: 2, parentVisits: 4, moveKey: 800 },
      { status: 2, localIndex: NONE, edgeSlot: NONE, child: NONE, parentVisits: 0, moveKey: NONE },
    ]);
    expect(() => decodeResults(buf, 3)).toThrow(GpuSelectionError);
  });
});

describe('device limits and acquisition', () => {
  it('accepts the WebGPU default limits', () => {
    expect(() => checkDeviceLimits(DEFAULT_LIMITS)).not.toThrow();
  });

  it.each([
    ['maxStorageBuffersPerShaderStage', 5],
    ['maxUniformBuffersPerShaderStage', 0],
    ['maxBindingsPerBindGroup', 6],
    ['maxComputeInvocationsPerWorkgroup', 128],
    ['maxComputeWorkgroupSizeX', 255],
    ['maxComputeWorkgroupStorageSize', 5135],
    ['maxComputeWorkgroupsPerDimension', 0],
    ['maxUniformBufferBindingSize', 16],
  ] as const)('rejects %s = %i', (name, value) => {
    const error = (() => {
      try {
        checkDeviceLimits({ ...DEFAULT_LIMITS, [name]: value });
      } catch (e) {
        return e as GpuSelectionError;
      }
      return null;
    })();
    expect(error?.code).toBe('device-limits');
    expect(error?.message).toContain(name);
  });

  const adapter = (info: Partial<GpuAdapterLike['info']>, device: GpuDeviceLike = new MockDevice().asDevice()) => {
    const calls: unknown[][] = [];
    const a: GpuAdapterLike = {
      info: { vendor: 'nvidia', architecture: 'blackwell', device: 'rtx', description: 'D3D12', ...info },
      requestDevice: async (...args: unknown[]) => {
        calls.push(args);
        return device;
      },
    };
    return { a, calls };
  };
  const gpuOf = (a: GpuAdapterLike | null): GpuLike => ({ requestAdapter: async () => a });

  it('requests a device with default limits from a hardware adapter', async () => {
    const { a, calls } = adapter({});
    const gpu = gpuOf(a);
    const acquired = await acquireSelectionDevice(gpu, { powerPreference: 'high-performance' });
    expect(acquired.adapter.vendor).toBe('nvidia');
    expect(calls).toEqual([[]]);
    // The GPU object is returned (and retained for the device's lifetime), since dawn.node crashes if it is collected early
    expect(acquired.gpu).toBe(gpu);
  });

  it('fails explicitly without WebGPU, without an adapter, or with a software adapter, never requesting a device', async () => {
    await expectGpuReject(acquireSelectionDevice(undefined as unknown as GpuLike), 'webgpu-unavailable');
    await expectGpuReject(acquireSelectionDevice(gpuOf(null)), 'webgpu-unavailable');
    for (const info of [{ isFallbackAdapter: true }, { device: 'microsoft-basic-render-driver', description: 'Microsoft Basic Render Driver' }, { description: 'SwiftShader Device' }]) {
      const { a, calls } = adapter(info);
      await expectGpuReject(acquireSelectionDevice(gpuOf(a)), 'webgpu-unavailable');
      expect(calls).toEqual([]);
    }
    expect(SOFTWARE_ADAPTER_PATTERN.test('Intel(R) Graphics')).toBe(false);
    expect(SOFTWARE_ADAPTER_PATTERN.test('NVIDIA GeForce RTX 5060 Laptop GPU')).toBe(false);
  });

  it('destroys the device it acquired when the device limits are too small', async () => {
    const mock = new MockDevice({ ...DEFAULT_LIMITS, maxComputeInvocationsPerWorkgroup: 64 });
    const { a } = adapter({}, mock.asDevice());
    await expectGpuReject(acquireSelectionDevice(gpuOf(a)), 'device-limits');
    expect(mock.destroyCount).toBe(1);
  });
});

describe('error scopes', () => {
  it('pops every scope it pushes, even when the work throws, and reports captured errors as webgpu-error', async () => {
    const mock = new MockDevice();
    await expect(withErrorScopes(mock.asDevice(), 'nothing', () => 3)).resolves.toBe(3);
    await expect(withErrorScopes(mock.asDevice(), 'throwing', () => { throw new RangeError('boom'); })).rejects.toThrow(RangeError);
    expect(mock.scopeStack).toHaveLength(0);
    mock.failAt = { call: 'createBuffer', filter: 'out-of-memory', message: 'no memory' };
    const error = await expectGpuReject(
      withErrorScopes(mock.asDevice(), 'allocation', () => mock.createBuffer({ size: 4, usage: BUFFER_USAGE.STORAGE })),
      'webgpu-error',
    );
    expect(error.message).toContain('out-of-memory: no memory');
    expect(mock.scopeStack).toHaveLength(0);
  });
});

describe('immutable upload (§3.2)', () => {
  it('creates node, edge and table buffers mapped at creation, with STORAGE | COPY_SRC and no COPY_DST, holding the exact bytes', async () => {
    const { mock, snapshot, tables } = await setup();
    const byLabel = (label: string) => mock.created.find((b) => b.label === label)!;
    for (const [label, bytes] of [['pcz-nodes', TREE.nodeBytes], ['pcz-edges', TREE.edgeBytes], ['pcz-tables', new Uint8Array(TABLES.packed.buffer)]] as const) {
      const buffer = byLabel(label);
      expect(buffer.usage).toBe(IMMUTABLE_USAGE);
      expect(buffer.usage & BUFFER_USAGE.COPY_DST).toBe(0);
      expect(buffer.mapped).toBe(false);
      expect(buffer.data).toEqual(bytes);
    }
    expect([snapshot.nodeCount, snapshot.edgeCount, snapshot.maxVisitSum, snapshot.maxEdgeCount]).toEqual([TREE.nodeCount, TREE.edgeCount, 4, 3]);
    expect([tables.length, tables.unvisitedValue32]).toEqual([5, Math.fround(0.1)]);
  });

  it('pads a snapshot without edges to one zeroed edge record', async () => {
    const mock = new MockDevice();
    const lone = await uploadSnapshot(mock.asDevice(), serializeTree(terminal()));
    expect((lone.edges as unknown as MockBuffer).size).toBe(20);
    expect([...(lone.edges as unknown as MockBuffer).data]).toEqual(new Array(20).fill(0));
  });

  it('rejects inconsistent byte lengths and buffers above the storage binding limit, creating nothing', async () => {
    const mock = new MockDevice({ ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 64 });
    await expectGpuReject(uploadSnapshot(mock.asDevice(), { ...TREE, nodeCount: TREE.nodeCount - 1 }), 'invalid-request');
    await expectGpuReject(uploadSnapshot(mock.asDevice(), { ...TREE, edgeBytes: TREE.edgeBytes.subarray(1) }), 'invalid-request');
    await expectGpuReject(uploadSnapshot(mock.asDevice(), { ...TREE, maxVisitSum: -1 }), 'invalid-request');
    await expectGpuReject(uploadSnapshot(mock.asDevice(), TREE), 'device-limits');
    await expectGpuReject(uploadSelectionTables(mock.asDevice(), buildSelectionTables(TABLES.options, 9)), 'device-limits');
    await expectGpuReject(uploadSelectionTables(mock.asDevice(), { ...TABLES, packed: new Float32Array(3) }), 'invalid-request');
    expect(mock.created).toHaveLength(0);
  });

  it('destroys what it created when WebGPU reports an upload error', async () => {
    const mock = new MockDevice();
    mock.failAt = { call: 'createBuffer', filter: 'out-of-memory', message: 'oom' };
    await expectGpuReject(uploadSnapshot(mock.asDevice(), TREE), 'webgpu-error');
    expect(mock.liveBuffers.size).toBe(0);
  });

  it('destroys buffers once, idempotently', async () => {
    const { mock, snapshot, tables } = await setup();
    snapshot.destroy();
    snapshot.destroy();
    tables.destroy();
    expect([snapshot.destroyed, tables.destroyed]).toEqual([true, true]);
    expect(mock.liveBuffers.size).toBe(0);
  });
});

describe('pipeline creation', () => {
  it('compiles SELECT_WGSL once and creates two auto-layout pipelines synchronously, DIAG = 0 and DIAG = 1', async () => {
    const { mock } = await setup();
    expect(mock.shaderCodes).toEqual([SELECT_WGSL]);
    expect(mock.pipelines).toEqual([
      { constants: { DIAG: 0 }, layout: 'auto', entryPoint: 'main' },
      { constants: { DIAG: 1 }, layout: 'auto', entryPoint: 'main' },
    ]);
    expect(mock.asyncPipelineCalls).toBe(0);
    expect(mock.scopeStack).toHaveLength(0);
  });

  it('fails with webgpu-error on a compilation error or a pipeline validation error', async () => {
    const mock = new MockDevice();
    mock.compilationMessages = [{ type: 'error', message: 'unknown identifier', lineNum: 3, linePos: 9 }];
    expect((await expectGpuReject(GpuSelector.create(mock.asDevice()), 'webgpu-error')).message).toContain('3:9 unknown identifier');
    const second = new MockDevice();
    second.failAt = { call: 'createComputePipeline', filter: 'validation', message: 'binding mismatch' };
    expect((await expectGpuReject(GpuSelector.create(second.asDevice()), 'webgpu-error')).message).toContain('binding mismatch');
    expect(second.scopeStack).toHaveLength(0);
  });

  it('ignores warnings, and rejects a device whose limits cannot run the kernel', async () => {
    const mock = new MockDevice();
    mock.compilationMessages = [{ type: 'warning', message: 'unused', lineNum: 1, linePos: 1 }];
    await expect(GpuSelector.create(mock.asDevice())).resolves.toBeInstanceOf(GpuSelector);
    await expectGpuReject(GpuSelector.create(new MockDevice({ ...DEFAULT_LIMITS, maxStorageBuffersPerShaderStage: 4 }).asDevice()), 'device-limits');
  });
});

describe('select: bindings, dispatch and readback', () => {
  it('binds the seven buffers of §3.2, writes requests and Params, dispatches a 256-thread grid per request, and returns results in order', async () => {
    const { mock, snapshot, tables, selector } = await setup();
    const batch = await selector.select(snapshot, tables, [0, 1, 0xffffffff]);
    expect(mock.bindGroups).toHaveLength(1);
    const bound = new Map(mock.bindGroups[0]!.map((e) => [e.binding, e.buffer]));
    expect([...bound.keys()].sort()).toEqual(Object.values(SELECT_BINDINGS).sort());
    expect(bound.get(SELECT_BINDINGS.nodes)).toBe(snapshot.nodes);
    expect(bound.get(SELECT_BINDINGS.edges)).toBe(snapshot.edges);
    expect(bound.get(SELECT_BINDINGS.tables)).toBe(tables.buffer);
    expect(bound.get(SELECT_BINDINGS.requests)!.usage).toBe(BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST);
    expect(bound.get(SELECT_BINDINGS.params)!.usage).toBe(BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
    expect(bound.get(SELECT_BINDINGS.results)!.usage).toBe(BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC);
    expect(bound.get(SELECT_BINDINGS.diag)!.size).toBe(16);
    expect([...new Uint32Array(bound.get(SELECT_BINDINGS.requests)!.data.buffer)]).toEqual([0, 1, 0xffffffff]);
    const params = new DataView(bound.get(SELECT_BINDINGS.params)!.data.buffer);
    expect([0, 4, 8, 12, 20].map((o) => params.getUint32(o, true))).toEqual([TREE.nodeCount, 5, 3, 3, 0]);
    expect(params.getFloat32(16, true)).toBe(Math.fround(0.1));
    expect(mock.dispatches.map((d) => [d.grid, d.constants])).toEqual([[[3, 1, 1], { DIAG: 0 }]]);
    expect(batch.dispatches).toEqual([{ requests: 3, gridWidth: 3, gridHeight: 1 }]);
    expect(batch.results.map((r) => [r.localIndex, r.edgeSlot])).toEqual([[0, 0], [1, 1], [2, 0xffffffff]]);
    expect(batch.diagnostics).toBeNull();
  });

  it('never writes the snapshot or table buffers, and destroys every per-call buffer', async () => {
    const { mock, snapshot, tables, selector } = await setup();
    await selector.select(snapshot, tables, [0, 0, 1], { diagnostics: true });
    await selector.select(snapshot, tables, new Uint32Array([1]));
    for (const buffer of [snapshot.nodes, snapshot.edges, tables.buffer] as unknown as MockBuffer[]) expect(buffer.writes).toEqual([]);
    expect(transient(mock)).toEqual([]);
    expect(mock.liveBuffers.size).toBe(3);
  });

  it('uses the DIAG pipeline with stride maxEdgeCount and returns q, u, score per (request, edge)', async () => {
    const { mock, snapshot, tables, selector } = await setup();
    const batch = await selector.select(snapshot, tables, [0, 1], { diagnostics: true });
    expect(mock.dispatches[0]!.constants).toEqual({ DIAG: 1 });
    expect(batch.diagStride).toBe(3);
    expect(batch.diagnostics).toHaveLength(2 * 3 * 3);
    // Request 1, edge 2: q = 1, u = 2, score = 3 from the mock's hook
    expect([...batch.diagnostics!.subarray((1 * 3 + 2) * 3, (1 * 3 + 2) * 3 + 3)]).toEqual([1, 2, 3]);
  });

  it('splits requests into several dispatches when the storage limit requires it, keeping request order', async () => {
    // 32 bytes per result and a 4096-byte limit give at most 128 requests per dispatch; the snapshot and tables still fit
    const { mock, snapshot, tables, selector } = await setup({ ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 4096 });
    const nodes = Array.from({ length: 300 }, (_, i) => i % 2);
    const batch = await selector.select(snapshot, tables, nodes);
    expect(batch.dispatches.map((d) => d.requests)).toEqual([128, 128, 44]);
    expect(batch.results.map((r) => r.edgeSlot)).toEqual(nodes);
    expect(batch.results.map((r) => r.localIndex)).toEqual([...Array(128).keys(), ...Array(128).keys(), ...Array(44).keys()]);
    expect(transient(mock)).toEqual([]);
  });

  it('uses a 2D grid beyond maxComputeWorkgroupsPerDimension requests', async () => {
    const { mock, snapshot, tables, selector } = await setup({ ...DEFAULT_LIMITS, maxComputeWorkgroupsPerDimension: 16 });
    const batch = await selector.select(snapshot, tables, new Uint32Array(40));
    expect(mock.dispatches.map((d) => d.grid)).toEqual([[16, 3, 1]]);
    const params = new DataView(mock.bindGroups[0]!.find((e) => e.binding === 4)!.buffer.data.buffer);
    expect([params.getUint32(8, true), params.getUint32(12, true)]).toEqual([40, 16]);
    expect(batch.results).toHaveLength(40);
  });

  it('returns 200,000 results from one dispatch without overflowing the call stack', async () => {
    const { snapshot, tables, selector } = await setup();
    const batch = await selector.select(snapshot, tables, new Uint32Array(200_000));
    expect(batch.results).toHaveLength(200_000);
    expect(batch.dispatches).toEqual([{ requests: 200_000, gridWidth: 65535, gridHeight: 4 }]);
    expect(batch.results[199_999]!.localIndex).toBe(199_999);
  });

  it('returns an empty batch for no requests without touching the GPU', async () => {
    const { mock, snapshot, tables, selector } = await setup();
    const before = mock.created.length;
    expect((await selector.select(snapshot, tables, [])).results).toEqual([]);
    expect(mock.created.length).toBe(before);
  });
});

describe('select: preconditions fail explicitly before any GPU work', () => {
  it.each([[[-1]], [[1.5]], [[2 ** 32]], [[Number.NaN]], [['3' as unknown as number]], ['0' as unknown as number[]]])('rejects request indices %j', async (nodes) => {
    const { mock, snapshot, tables, selector } = await setup();
    const before = mock.created.length;
    await expectGpuReject(selector.select(snapshot, tables, nodes as number[]), 'invalid-request');
    expect(mock.created.length).toBe(before);
  });

  it('rejects tables shorter than maxVisitSum + 1, resources of another device, destroyed resources, and a disposed selector', async () => {
    const { device, snapshot, tables, selector } = await setup();
    const short = await uploadSelectionTables(device, buildSelectionTables(TABLES.options, 4));
    expect((await expectGpuReject(selector.select(snapshot, short, [0]), 'invalid-request')).message).toContain('≥ 5');
    const other = await setup();
    await expectGpuReject(selector.select(other.snapshot, tables, [0]), 'invalid-request');
    await expectGpuReject(selector.select(snapshot, other.tables, [0]), 'invalid-request');
    const gone = await uploadSnapshot(device, TREE);
    gone.destroy();
    await expectGpuReject(selector.select(gone, tables, [0]), 'resource-destroyed');
    short.destroy();
    selector.dispose();
    await expectGpuReject(selector.select(snapshot, tables, [0]), 'resource-destroyed');
  });

  it('refuses diagnostics that cannot fit one request in a storage binding', async () => {
    const moves = allStructuralStrings().filter((t) => t.length === 4 && t.slice(0, 2) !== t.slice(2)).slice(0, 400);
    const wide = serializeTree(expanded(moves.map((m) => edgeOf(m, 1 / 400))));
    const mock = new MockDevice({ ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 8192 });
    const snapshot = await uploadSnapshot(mock.asDevice(), wide);
    const tables = await uploadSelectionTables(mock.asDevice(), buildSelectionTables(TABLES.options, 1));
    const selector = await GpuSelector.create(mock.asDevice());
    // 400 edges × 3 values × 4 bytes = 4800 bytes per request fits; with a 4096-byte limit it does not
    await expect(selector.select(snapshot, tables, [0], { diagnostics: true })).resolves.toBeDefined();
    mock.limits = { ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 4096 };
    await expectGpuReject(selector.select(snapshot, tables, [0], { diagnostics: true }), 'device-limits');
  });
});

describe('select: WebGPU failures', () => {
  it('reports a submit validation error as webgpu-error and still destroys every per-call buffer', async () => {
    const { mock, snapshot, tables, selector } = await setup();
    mock.failAt = { call: 'submit', filter: 'validation', message: 'bad dispatch' };
    expect((await expectGpuReject(selector.select(snapshot, tables, [0]), 'webgpu-error')).message).toContain('bad dispatch');
    expect(transient(mock)).toEqual([]);
    expect(mock.scopeStack).toHaveLength(0);
  });

  it('reports a mapping failure as readback-failed and destroys every per-call buffer', async () => {
    const { mock, snapshot, tables, selector } = await setup();
    mock.failMap = 'OperationError: map failed';
    await expectGpuReject(selector.select(snapshot, tables, [0]), 'readback-failed');
    expect(transient(mock)).toEqual([]);
  });

  it('reports device loss before a call, and loss that makes a pending map fail, as device-lost', async () => {
    const before = await setup();
    before.mock.lose('driver reset');
    await Promise.resolve();
    expect((await expectGpuReject(before.selector.select(before.snapshot, before.tables, [0]), 'device-lost')).message).toContain('driver reset');

    const during = await setup();
    during.mock.onDispatch = () => during.mock.lose('removed');
    await expectGpuReject(during.selector.select(during.snapshot, during.tables, [0]), 'device-lost');
    expect(transient(during.mock)).toEqual([]);
  });
});
