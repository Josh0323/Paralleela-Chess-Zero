/**
 * The minimal ONNX reader (src/engine/lc0/onnx.ts) on hand-encoded protobuf, and the attention-network reader on the real model
 *
 * The real-model checks are skipped when the model is missing, as in reference.test.ts
 */

import { describe, expect, it } from 'vitest';

import { Lc0Error } from '../../../src/index.js';
import { attentionNetworkFromOnnx, readAttentionNetwork } from '../../../src/engine/lc0/attention-weights.js';
import { readOnnxModel, type OnnxModel } from '../../../src/engine/lc0/onnx.js';

// A protobuf writer just big enough for these tests
const varint = (value: number | bigint): number[] => {
  let v = BigInt.asUintN(64, BigInt(value));
  const out: number[] = [];
  do {
    const byte = Number(v & 0x7fn);
    v >>= 7n;
    out.push(v === 0n ? byte : byte | 0x80);
  } while (v !== 0n);
  return out;
};
const key = (field: number, wire: number): number[] => varint(field * 8 + wire);
const bytesField = (field: number, payload: readonly number[]): number[] => [...key(field, 2), ...varint(payload.length), ...payload];
const stringField = (field: number, text: string): number[] => bytesField(field, [...new TextEncoder().encode(text)]);
const varintField = (field: number, value: number | bigint): number[] => [...key(field, 0), ...varint(value)];
const float32Bytes = (values: readonly number[]): number[] => [...new Uint8Array(Float32Array.from(values).buffer)];
const int64Bytes = (values: readonly bigint[]): number[] => [...new Uint8Array(BigInt64Array.from(values).buffer)];
const model = (graph: readonly number[]): Uint8Array =>
  Uint8Array.from([...varintField(1, 8), ...stringField(2, 'test'), ...bytesField(7, graph), ...bytesField(8, [...varintField(2, 17)])]);

describe('readOnnxModel', () => {
  it('decodes raw, packed and unpacked initializers, at any byte alignment', () => {
    const graph = [
      ...stringField(2, 'graph name'),
      // An odd-length field first, so the raw data below is not 4-byte aligned
      ...bytesField(5, [...varintField(1, 2), ...varintField(1, 2), ...varintField(2, 1), ...stringField(8, 'raw'), ...bytesField(9, float32Bytes([1, -2, 3.5, 0.25]))]),
      ...bytesField(5, [...bytesField(1, [...varint(3)]), ...varintField(2, 1), ...stringField(8, 'packed'), ...bytesField(4, float32Bytes([0.5, 1.5, -7]))]),
      ...bytesField(5, [...varintField(1, 4), ...varintField(2, 7), ...stringField(8, 'shape'), ...bytesField(9, int64Bytes([-1n, 64n, 8n, 32n]))]),
      ...bytesField(5, [...varintField(1, 2), ...varintField(2, 7), ...stringField(8, 'unpacked int64'), ...varintField(7, -1), ...varintField(7, 5)]),
      ...bytesField(5, [...varintField(1, 1), ...varintField(2, 6), ...stringField(8, 'int32'), ...bytesField(5, varint(42))]),
    ];
    const { initializers } = readOnnxModel(model(graph));
    expect(initializers.get('raw')).toEqual({ name: 'raw', dims: [2, 2], data: Float32Array.from([1, -2, 3.5, 0.25]) });
    expect(initializers.get('packed')).toEqual({ name: 'packed', dims: [3], data: Float32Array.from([0.5, 1.5, -7]) });
    expect(initializers.get('shape')!.data).toEqual(Int32Array.from([-1, 64, 8, 32]));
    expect(initializers.get('unpacked int64')!.data).toEqual(Int32Array.from([-1, 5]));
    expect(initializers.get('int32')!.data).toEqual(Int32Array.from([42]));
  });

  it('decodes node names, op types and float and int attributes, skipping other attribute types', () => {
    const epsilon = [...stringField(1, 'epsilon'), ...key(2, 5), ...float32Bytes([1e-3]), ...varintField(20, 1)];
    const axis = [...stringField(1, 'axis'), ...varintField(3, -1), ...varintField(20, 2)];
    const perm = [...stringField(1, 'perm'), ...varintField(8, 0), ...varintField(8, 2), ...varintField(20, 7)];
    const node = [...stringField(1, 'x'), ...stringField(2, 'y'), ...stringField(3, '/ln'), ...stringField(4, 'LayerNormalization')];
    const { nodes } = readOnnxModel(model(bytesField(1, [...node, ...bytesField(5, epsilon), ...bytesField(5, axis), ...bytesField(5, perm)])));
    expect(nodes).toHaveLength(1);
    expect(nodes[0]!.name).toBe('/ln');
    expect(nodes[0]!.opType).toBe('LayerNormalization');
    expect([...nodes[0]!.attributes]).toEqual([
      ['epsilon', Math.fround(1e-3)],
      ['axis', -1],
    ]);
  });

  it.each([
    ['truncated input', model([]).subarray(0, 5)],
    ['no graph', Uint8Array.from(varintField(1, 8))],
    ['external data', model(bytesField(5, [...varintField(1, 1), ...varintField(2, 1), ...stringField(8, 'w'), ...varintField(14, 1)]))],
    ['float16 data', model(bytesField(5, [...varintField(1, 1), ...varintField(2, 10), ...stringField(8, 'h'), ...bytesField(9, [0, 0])]))],
    ['wrong data length', model(bytesField(5, [...varintField(1, 2), ...varintField(2, 1), ...stringField(8, 'w'), ...bytesField(9, float32Bytes([1]))]))],
    ['int64 outside int32', model(bytesField(5, [...varintField(1, 1), ...varintField(2, 7), ...stringField(8, 'i'), ...bytesField(9, int64Bytes([2n ** 40n]))]))],
  ])('rejects %s with invalid-network', (_, bytes) => {
    expect(() => readOnnxModel(bytes)).toThrow(expect.objectContaining({ name: 'Lc0Error', code: 'invalid-network' }));
  });
});

// The real model, read through Node's fs without Node typings (see reference.test.ts)
interface NodeFs {
  existsSync(path: string): boolean;
  readFileSync(path: string): Uint8Array;
}
interface NodeUrl {
  fileURLToPath(url: URL): string;
}
const NODE_FS = 'node:fs';
const NODE_URL = 'node:url';
const { existsSync, readFileSync } = (await import(NODE_FS)) as NodeFs;
const { fileURLToPath } = (await import(NODE_URL)) as NodeUrl;
const MODEL_PATH = fileURLToPath(new URL('../../../app/public/models/t1-256x10.onnx', import.meta.url));
const bytes = existsSync(MODEL_PATH) ? readFileSync(MODEL_PATH) : undefined;

describe.skipIf(bytes === undefined)(`readAttentionNetwork (${MODEL_PATH})`, () => {
  it('reads the T1 256x10 architecture', () => {
    const w = readAttentionNetwork(bytes!);
    expect({ embedding: w.embedding, heads: w.heads, encoders: w.encoders.length, positionChannels: w.positionChannels }).toEqual({
      embedding: 256,
      heads: 8,
      encoders: 10,
      positionChannels: 64,
    });
    const e = w.encoders[9]!;
    expect([e.qkv.inputs, e.qkv.outputs, e.ffn1.outputs, e.smolgen.compress.outputs, e.smolgen.dense1.outputs, e.smolgen.dense2.outputs]).toEqual([
      256, 768, 1024, 32, 256, 2048,
    ]);
    expect(e.ln1.epsilon).toBeCloseTo(1e-6, 12);
    expect(e.smolgen.ln1.epsilon).toBeCloseTo(1e-3, 9);
    expect(e.qkScale).toBeCloseTo(1 / Math.sqrt(32), 6);
    expect(w.policy.qk.outputs).toBe(512);
    expect(w.policy.mapping).toHaveLength(1858);
  });

  it('places Q, K and V side by side in the fused projection', () => {
    const onnx = readOnnxModel(bytes!);
    const qkv = attentionNetworkFromOnnx(onnx).encoders[3]!.qkv;
    const k = onnx.initializers.get('/encoder3/mha/K/w/w')!.data;
    const kBias = onnx.initializers.get('/encoder3/mha/K/b/w')!.data;
    for (const [row, col] of [[0, 0], [17, 200], [255, 255]] as const) {
      expect(qkv.weights[row * 768 + 256 + col]).toBe(k[row * 256 + col]);
    }
    expect(qkv.bias![256 + 9]).toBe(kBias[9]);
  });

  it.each([
    ['a missing initializer', (m: Mutable) => m.initializers.delete('/encoder4/ffn/dense2/w/w')],
    ['a different FFN activation', (m: Mutable) => m.nodes.splice(m.nodes.findIndex((n) => n.name === '/encoder0/ffn/dense1/sqrrelu/relu'), 1)],
  ])('rejects a model with %s', (_, mutate) => {
    const onnx = readOnnxModel(bytes!);
    const mutable: Mutable = { initializers: new Map(onnx.initializers), nodes: [...onnx.nodes] };
    mutate(mutable);
    expect(() => attentionNetworkFromOnnx(mutable)).toThrow(Lc0Error);
  });
});

interface Mutable extends OnnxModel {
  readonly initializers: Map<string, OnnxModel['initializers'] extends ReadonlyMap<string, infer T> ? T : never>;
  readonly nodes: OnnxModel['nodes'][number][];
}
