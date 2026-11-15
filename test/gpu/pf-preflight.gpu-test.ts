/**
 * PF-1 to PF-6 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.2): the device assumptions A1–A4 and the §3 layout, on real hardware
 *
 * PF-1, PF-2, PF-3 and PF-6 are assertions; PF-4 (subnormals) and PF-5 (FMA) are recorded for the report and never fail
 */

import { afterAll, describe, expect, it } from 'vitest';

import { BUFFER_USAGE, MAP_MODE_READ, SOFTWARE_ADAPTER_PATTERN } from '../../src/gpu/device.js';
import { EDGE_RECORD_BYTES, NODE_HEADER_BYTES } from '../../src/gpu/layout.js';
import { SELECT_DIAG_OVERRIDE, SELECT_ENTRY_POINT, SELECT_WGSL } from '../../src/gpu/select.wgsl.js';
import { createRng } from '../../src/index.js';
import { ADAPTER, BACKEND, HARDWARE_BACKENDS, useGpu, writeReport } from './harness.js';

const gpu = useGpu();
const record: Record<string, unknown> = {};
afterAll(() => writeReport('preflight', record));

/** Runs a one-off compute kernel on raw float inputs and returns its f32 output */
async function compute(code: string, inputs: readonly Float32Array[], outputLength: number, workgroups: number): Promise<Float32Array> {
  const device = gpu.ctx().device as unknown as GPUDevice;
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const buffers = inputs.map((data) => {
    const b = device.createBuffer({ size: data.byteLength, usage: BUFFER_USAGE.STORAGE, mappedAtCreation: true });
    new Float32Array(b.getMappedRange()).set(data);
    b.unmap();
    return b;
  });
  const out = device.createBuffer({ size: outputLength * 4, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
  const staging = device.createBuffer({ size: outputLength * 4, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [...buffers, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups);
  pass.end();
  encoder.copyBufferToBuffer(out, 0, staging, 0, outputLength * 4);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(MAP_MODE_READ);
  const result = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  for (const b of [...buffers, out, staging]) b.destroy();
  return result;
}

const N = 1 << 20;
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
const ordered = (x: number) => {
  f32[0] = x;
  const u = u32[0]!;
  return u & 0x80000000 ? -(u & 0x7fffffff) : u;
};
const ulpDistance = (x: number, y: number) => Math.abs(ordered(x) - ordered(y));

describe(`GPU preflight on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('PF-1: the adapter is hardware-backed, on an allowlisted backend, and matches the requested name', () => {
    const { acquired } = gpu.ctx();
    const info = acquired.adapter;
    // GPUAdapterInfo has no backend field in dawn.node 0.6.2; the device was requested with Dawn's backend= restricted to BACKEND (§8)
    expect(HARDWARE_BACKENDS).toContain(BACKEND);
    expect(info.isFallbackAdapter).toBe(false);
    expect(SOFTWARE_ADAPTER_PATTERN.test(`${info.vendor} ${info.device} ${info.description} ${ADAPTER}`)).toBe(false);
    expect(info.vendor).not.toBe('');
    record['adapter'] = { requested: ADAPTER, backend: BACKEND, backendSource: 'dawn backend= request option', vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description, isFallbackAdapter: info.isFallbackAdapter };
    const usage = gpu.ctx().dawn.globals['GPUBufferUsage'] as Record<string, number>;
    for (const [name, value] of Object.entries(BUFFER_USAGE)) expect(usage[name], name).toBe(value);
    expect((gpu.ctx().dawn.globals['GPUMapMode'] as Record<string, number>)['READ']).toBe(MAP_MODE_READ);
  });

  it('PF-2 and PF-3: + and × are correctly rounded and ÷ is within 2.5 ULP on 2^20 seeded pairs', async () => {
    gpu.ctx();
    const rng = createRng(17);
    const a = new Float32Array(N);
    const b = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      a[i] = (rng() * 2 - 1) * 2 ** (Math.floor(rng() * 40) - 20);
      b[i] = (1 + rng()) * 2 ** (Math.floor(rng() * 40) - 20);
    }
    const code = `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  o[3u * i] = a[i] + b[i];
  o[3u * i + 1u] = a[i] * b[i];
  o[3u * i + 2u] = a[i] / b[i];
}`;
    const o = await compute(code, [a, b], 3 * N, N / 256);
    let addMismatch = 0;
    let mulMismatch = 0;
    let maxDivUlp = 0;
    for (let i = 0; i < N; i++) {
      if (o[3 * i] !== Math.fround(a[i]! + b[i]!)) addMismatch++;
      if (o[3 * i + 1] !== Math.fround(a[i]! * b[i]!)) mulMismatch++;
      maxDivUlp = Math.max(maxDivUlp, ulpDistance(o[3 * i + 2]!, Math.fround(a[i]! / b[i]!)));
    }
    record['PF-2'] = { samples: N, addNotCorrectlyRounded: addMismatch, mulNotCorrectlyRounded: mulMismatch };
    record['PF-3'] = { samples: N, maxDivisionUlpFromCorrectlyRounded: maxDivUlp };
    expect([addMismatch, mulMismatch]).toEqual([0, 0]);
    // One ULP of the correctly rounded result plus the 2.5-ULP allowance from the exact quotient bounds it by 3 ULP from fround(a / b)
    expect(maxDivUlp).toBeLessThanOrEqual(3);
  });

  it('PF-4 and PF-5: subnormal handling and FMA contraction are recorded', async () => {
    gpu.ctx();
    const fx = 1 + 2 ** -12;
    const a = new Float32Array([2 ** -130, 2 ** -70, fx, 0]);
    const b = new Float32Array([1, 2 ** -60, fx, 0]);
    const c = new Float32Array([0, 0, -(1 + 2 ** -11), 0]);
    const code = `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> c: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(4) fn main(@builtin(local_invocation_index) i: u32) { o[i] = a[i] * b[i] + c[i]; }`;
    const o = await compute(code, [a, b, c], 4, 1);
    record['PF-4'] = { subnormalInputTimesOne: o[0], subnormalProduct: o[1], flushesSubnormals: o[0] === 0 && o[1] === 0 };
    record['PF-5'] = { fmaProbe: o[2], fused: o[2] === 2 ** -24, unfusedExpected: 0 };
    expect(Number.isFinite(o[0]!) && Number.isFinite(o[2]!)).toBe(true);
  });

  it('PF-6: struct strides and offsets, the 32-byte Params binding, the binding count, and a clean compile', async () => {
    const { device: raw } = gpu.ctx();
    const device = raw as unknown as GPUDevice;
    // Strides from arrayLength and offsets from known patterns
    const structs = SELECT_WGSL.slice(0, SELECT_WGSL.indexOf('@group'));
    const code = `${structs}
@group(0) @binding(0) var<storage, read> nodes: array<NodeHeader>;
@group(0) @binding(1) var<storage, read> edges: array<EdgeRecord>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(1) fn main() {
  o[0] = arrayLength(&nodes); o[1] = arrayLength(&edges);
  o[2] = nodes[2].visitSum; o[3] = nodes[2].flags;
  o[4] = bitcast<u32>(edges[4].prior); o[5] = bitcast<u32>(edges[4].totalValue);
  o[6] = edges[4].visits; o[7] = edges[4].child; o[8] = edges[4].moveKey;
  o[9] = params.diagStride; o[10] = bitcast<u32>(params.unvisitedValue);
}`;
    const nodeData = new Uint32Array(3 * 8).map((_, i) => 100 + i);
    const edgeData = new ArrayBuffer(5 * EDGE_RECORD_BYTES);
    const ev = new DataView(edgeData);
    for (let i = 0; i < 5; i++) {
      ev.setFloat32(20 * i, i + 0.5, true);
      ev.setFloat32(20 * i + 4, -(i + 0.25), true);
      ev.setUint32(20 * i + 8, 10 + i, true);
      ev.setUint32(20 * i + 12, 20 + i, true);
      ev.setUint32(20 * i + 16, 30 + i, true);
    }
    const params = new ArrayBuffer(32);
    new DataView(params).setFloat32(16, -0.75, true);
    new DataView(params).setUint32(20, 9, true);
    const make = (data: ArrayBuffer, usage: number) => {
      const buffer = device.createBuffer({ size: data.byteLength, usage, mappedAtCreation: true });
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));
      buffer.unmap();
      return buffer;
    };
    const nodes = make(nodeData.buffer, BUFFER_USAGE.STORAGE);
    const edges = make(edgeData, BUFFER_USAGE.STORAGE);
    const uniform = make(params, BUFFER_USAGE.UNIFORM);
    const out = device.createBuffer({ size: 64, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
    const staging = device.createBuffer({ size: 64, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [nodes, edges, uniform, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(out, 0, staging, 0, 64);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(MAP_MODE_READ);
    const o = new Uint32Array(staging.getMappedRange().slice(0));
    const f = new Float32Array(o.buffer);
    staging.unmap();
    expect([o[0], o[1]]).toEqual([nodeData.byteLength / NODE_HEADER_BYTES, edgeData.byteLength / EDGE_RECORD_BYTES]);
    expect([o[2], o[3]]).toEqual([100 + 2 * 8 + 3, 100 + 2 * 8 + 7]);
    expect([f[4], f[5], o[6], o[7], o[8]]).toEqual([4.5, -4.25, 14, 24, 34]);
    expect([o[9], f[10]]).toEqual([9, -0.75]);

    // A 28-byte uniform binding is too small for Params and must fail validation
    const small = device.createBuffer({ size: 28, usage: BUFFER_USAGE.UNIFORM });
    device.pushErrorScope('validation');
    device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [nodes, edges, small, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const error = await device.popErrorScope();
    expect(error, 'a 28-byte Params binding must be rejected').not.toBeNull();
    for (const b of [nodes, edges, uniform, out, staging, small]) b.destroy();

    // The kernel compiles cleanly for both DIAG values with default limits, and uses at most the default 8 storage buffers
    const module = device.createShaderModule({ code: SELECT_WGSL });
    const info = await module.getCompilationInfo();
    expect(info.messages.map((m) => `${m.type}: ${m.message}`)).toEqual([]);
    for (const diag of [0, 1]) {
      device.pushErrorScope('validation');
      device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: SELECT_ENTRY_POINT, constants: { [SELECT_DIAG_OVERRIDE]: diag } } });
      expect(await device.popErrorScope(), `pipeline DIAG = ${diag}`).toBeNull();
    }
    expect(device.limits.maxStorageBuffersPerShaderStage).toBeGreaterThanOrEqual(6);
    record['PF-6'] = { strides: [NODE_HEADER_BYTES, EDGE_RECORD_BYTES], params: 32, compileMessages: info.messages.length, defaultLimits: { storageBuffers: device.limits.maxStorageBuffersPerShaderStage, invocations: device.limits.maxComputeInvocationsPerWorkgroup, workgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension, storageBinding: device.limits.maxStorageBufferBindingSize } };
  });
});
