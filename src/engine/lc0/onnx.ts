/**
 * A minimal ONNX reader: the initializers and the nodes of a model's main graph, decoded straight from the protobuf bytes
 *
 * Only what the hand-written WebGPU network needs is decoded: float32, int32 and int64 initializers stored inline
 * (raw_data or the typed repeated fields), and each node's name, op type and float or int attributes
 * Everything else in the file is skipped by wire type, so unknown or future fields never break parsing
 * Field numbers are those of onnx/onnx.proto (ModelProto.graph = 7, GraphProto.node = 1, GraphProto.initializer = 5, …)
 */

import { Lc0Error } from './errors.js';

export interface OnnxTensor {
  readonly name: string;
  readonly dims: readonly number[];
  /** float32 tensors decode to Float32Array; int32 and int64 tensors decode to Int32Array (int64 values must fit in int32) */
  readonly data: Float32Array | Int32Array;
}

export interface OnnxNode {
  readonly name: string;
  readonly opType: string;
  /** Float (FLOAT) and integer (INT) attributes; other attribute types are left out */
  readonly attributes: ReadonlyMap<string, number>;
}

export interface OnnxModel {
  readonly initializers: ReadonlyMap<string, OnnxTensor>;
  readonly nodes: readonly OnnxNode[];
}

const WIRE_VARINT = 0;
const WIRE_FIXED64 = 1;
const WIRE_BYTES = 2;
const WIRE_FIXED32 = 5;

// TensorProto.DataType
const FLOAT = 1;
const INT32 = 6;
const INT64 = 7;

// AttributeProto.AttributeType
const ATTRIBUTE_FLOAT = 1;
const ATTRIBUTE_INT = 2;

// TextDecoder exists in browsers and Node but not in the ES2022 lib this library compiles against
const decoder = new (globalThis as unknown as { TextDecoder: new () => { decode(bytes: Uint8Array): string } }).TextDecoder();

class Reader {
  readonly #bytes: Uint8Array;
  readonly #view: DataView;
  #pos: number;
  readonly #end: number;

  constructor(bytes: Uint8Array, start = 0, end = bytes.length) {
    this.#bytes = bytes;
    this.#view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.#pos = start;
    this.#end = end;
  }

  get done(): boolean {
    return this.#pos >= this.#end;
  }

  /** A varint as a 64-bit two's-complement integer */
  varint(): bigint {
    let result = 0n;
    for (let shift = 0n; shift < 70n; shift += 7n) {
      const byte = this.#byte();
      result |= BigInt(byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) return BigInt.asIntN(64, result);
    }
    throw malformed('varint longer than 10 bytes');
  }

  /** A varint that must be a non-negative safe integer, such as a length or a field key */
  size(): number {
    let result = 0;
    let scale = 1;
    for (let i = 0; i < 8; i++) {
      const byte = this.#byte();
      result += (byte & 0x7f) * scale;
      if ((byte & 0x80) === 0) return result;
      scale *= 128;
    }
    throw malformed('length or key varint is too large');
  }

  key(): { readonly field: number; readonly wire: number } {
    const key = this.size();
    return { field: Math.floor(key / 8), wire: key % 8 };
  }

  /** The bounds of a length-delimited field, which is then skipped */
  bytes(): { readonly start: number; readonly end: number } {
    const length = this.size();
    const start = this.#pos;
    const end = start + length;
    if (end > this.#end) throw malformed('length-delimited field runs past its message');
    this.#pos = end;
    return { start, end };
  }

  float32(): number {
    this.#need(4);
    const value = this.#view.getFloat32(this.#pos, true);
    this.#pos += 4;
    return value;
  }

  skip(wire: number): void {
    if (wire === WIRE_VARINT) this.varint();
    else if (wire === WIRE_FIXED64) this.#advance(8);
    else if (wire === WIRE_BYTES) this.bytes();
    else if (wire === WIRE_FIXED32) this.#advance(4);
    else throw malformed(`unsupported wire type ${wire}`);
  }

  sub(range: { readonly start: number; readonly end: number }): Reader {
    return new Reader(this.#bytes, range.start, range.end);
  }

  string(range: { readonly start: number; readonly end: number }): string {
    return decoder.decode(this.#bytes.subarray(range.start, range.end));
  }

  slice(range: { readonly start: number; readonly end: number }): Uint8Array {
    return this.#bytes.subarray(range.start, range.end);
  }

  #byte(): number {
    this.#need(1);
    return this.#bytes[this.#pos++]!;
  }

  #advance(n: number): void {
    this.#need(n);
    this.#pos += n;
  }

  #need(n: number): void {
    if (this.#pos + n > this.#end) throw malformed('field runs past its message');
  }
}

function malformed(detail: string): Lc0Error {
  return new Lc0Error('invalid-network', `ONNX model is malformed: ${detail}`);
}

/**
 * Reads the initializers and nodes of an ONNX model's main graph
 *
 * @throws Lc0Error with code 'invalid-network' when the bytes are not a parseable model, or an initializer uses
 *   external data, an unsupported data type, or an int64 value outside the int32 range
 */
export function readOnnxModel(bytes: Uint8Array): OnnxModel {
  const model = new Reader(bytes);
  let graph: Reader | undefined;
  while (!model.done) {
    const { field, wire } = model.key();
    if (field === 7 && wire === WIRE_BYTES) graph = model.sub(model.bytes());
    else model.skip(wire);
  }
  if (graph === undefined) throw malformed('the model has no graph');

  const initializers = new Map<string, OnnxTensor>();
  const nodes: OnnxNode[] = [];
  while (!graph.done) {
    const { field, wire } = graph.key();
    if (field === 1 && wire === WIRE_BYTES) nodes.push(readNode(graph.sub(graph.bytes())));
    else if (field === 5 && wire === WIRE_BYTES) {
      const tensor = readTensor(graph.sub(graph.bytes()));
      initializers.set(tensor.name, tensor);
    } else graph.skip(wire);
  }
  return { initializers, nodes };
}

function readTensor(r: Reader): OnnxTensor {
  const dims: number[] = [];
  let dataType = 0;
  let name = '';
  let raw: Uint8Array | undefined;
  const floats: number[] = [];
  const ints: bigint[] = [];
  while (!r.done) {
    const { field, wire } = r.key();
    if (field === 1) readRepeatedVarint(r, wire, (v) => dims.push(Number(v)));
    else if (field === 2 && wire === WIRE_VARINT) dataType = Number(r.varint());
    else if (field === 4) readRepeatedFloat(r, wire, floats);
    else if (field === 5 || field === 7) readRepeatedVarint(r, wire, (v) => ints.push(v));
    else if (field === 8 && wire === WIRE_BYTES) name = r.string(r.bytes());
    else if (field === 9 && wire === WIRE_BYTES) raw = r.slice(r.bytes());
    else if (field === 14 && wire === WIRE_VARINT) {
      if (r.varint() !== 0n) throw malformed(`initializer ${name || '(unnamed)'} uses external data`);
    } else r.skip(wire);
  }

  const count = dims.reduce((product, d) => product * d, 1);
  const fail = (detail: string): never => {
    throw malformed(`initializer ${name} ${detail}`);
  };
  let data: Float32Array | Int32Array;
  if (dataType === FLOAT) {
    if (raw !== undefined) {
      if (raw.byteLength !== count * 4) fail(`has ${raw.byteLength} bytes of data for ${count} float32 values`);
      // Copied, because raw data inside the protobuf is not necessarily 4-byte aligned
      // (and a Node Buffer's slice() is a view, so the copy is made explicitly)
      data = new Float32Array(count);
      new Uint8Array(data.buffer).set(raw);
    } else data = Float32Array.from(floats);
  } else if (dataType === INT32 || dataType === INT64) {
    let values: readonly (bigint | number)[] | Int32Array;
    if (raw !== undefined) {
      const width = dataType === INT32 ? 4 : 8;
      if (raw.byteLength !== count * width) fail(`has ${raw.byteLength} bytes of data for ${count} integers`);
      const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
      values =
        dataType === INT32
          ? Int32Array.from({ length: count }, (_, i) => view.getInt32(4 * i, true))
          : Array.from({ length: count }, (_, i) => view.getBigInt64(8 * i, true));
    } else values = ints;
    data = Int32Array.from(values as ArrayLike<bigint | number>, (v) => {
      const n = Number(v);
      if (n !== (n | 0)) fail(`holds ${v}, which does not fit in int32`);
      return n;
    });
  } else {
    return fail(`has unsupported data type ${dataType}`);
  }
  if (data.length !== count) fail(`has ${data.length} values for dims [${dims.join(', ')}]`);
  return { name, dims, data };
}

function readNode(r: Reader): OnnxNode {
  let name = '';
  let opType = '';
  const attributes = new Map<string, number>();
  while (!r.done) {
    const { field, wire } = r.key();
    if (field === 3 && wire === WIRE_BYTES) name = r.string(r.bytes());
    else if (field === 4 && wire === WIRE_BYTES) opType = r.string(r.bytes());
    else if (field === 5 && wire === WIRE_BYTES) {
      const attribute = readAttribute(r.sub(r.bytes()));
      if (attribute !== undefined) attributes.set(attribute.name, attribute.value);
    } else r.skip(wire);
  }
  return { name, opType, attributes };
}

function readAttribute(r: Reader): { readonly name: string; readonly value: number } | undefined {
  let name = '';
  let type = 0;
  let f: number | undefined;
  let i: bigint | undefined;
  while (!r.done) {
    const { field, wire } = r.key();
    if (field === 1 && wire === WIRE_BYTES) name = r.string(r.bytes());
    else if (field === 2 && wire === WIRE_FIXED32) f = r.float32();
    else if (field === 3 && wire === WIRE_VARINT) i = r.varint();
    else if (field === 20 && wire === WIRE_VARINT) type = Number(r.varint());
    else r.skip(wire);
  }
  if (type === ATTRIBUTE_FLOAT) return { name, value: f ?? 0 };
  if (type === ATTRIBUTE_INT) return { name, value: Number(i ?? 0n) };
  return undefined;
}

/** Repeated scalar fields may be packed (one length-delimited run) or not (one key per value); parsers must accept both */
function readRepeatedVarint(r: Reader, wire: number, push: (value: bigint) => void): void {
  if (wire === WIRE_VARINT) push(r.varint());
  else if (wire === WIRE_BYTES) {
    const packed = r.sub(r.bytes());
    while (!packed.done) push(packed.varint());
  } else r.skip(wire);
}

function readRepeatedFloat(r: Reader, wire: number, out: number[]): void {
  if (wire === WIRE_FIXED32) out.push(r.float32());
  else if (wire === WIRE_BYTES) {
    const packed = r.sub(r.bytes());
    while (!packed.done) out.push(packed.float32());
  } else r.skip(wire);
}
