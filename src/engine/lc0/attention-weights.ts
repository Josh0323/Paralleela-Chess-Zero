/**
 * Weights of an lc0 attention-body network (T1-256/T3/T82/BT3/BT4), looked up by the stable names `lc0 leela2onnx` gives them
 * The graph is checked against the architecture this code implements, so a different network fails here
 * Supported variants: a fixed (PE_MAP) or learned (PE_DENSE) position encoding, and the activations lc0 uses in the FFNs and smolgen
 * Dense matrices are row-major [inputs × outputs]: y = x · W + b
 */

import { LC0_INPUT_PLANES } from './encoding.js';
import { readOnnxModel, type OnnxModel, type OnnxTensor } from './onnx.js';
import { LC0_POLICY_SIZE } from './policy.js';

export type Activation = 'none' | 'mish' | 'swish' | 'sqrrelu' | 'relu';

export interface Dense {
  readonly inputs: number;
  readonly outputs: number;
  readonly weights: Float32Array;
  readonly bias: Float32Array | undefined;
}

export interface LayerNorm {
  readonly gamma: Float32Array;
  readonly beta: Float32Array;
  readonly epsilon: number;
}

/** dense2(activation(dense1 · x)) · alpha + x, then LayerNorm */
export interface FfnWeights {
  readonly dense1: Dense;
  readonly activation: Activation;
  readonly dense2: Dense;
  readonly alpha: number;
  readonly ln: LayerNorm;
}

/** Channels per attention head; every lc0 net but T1-512x15x8h uses 32 */
export const LC0_HEAD_DEPTH = 32;

/** The planes that a PE_DENSE network's position encoding is computed from: the side to move's and the opponent's pieces */
export const LC0_DENSE_POSITION_PLANES = 12;

export interface EncoderWeights {
  /** Columns [Q | K | V] */
  readonly qkv: Dense;
  readonly qkScale: number;
  readonly smolgen: {
    readonly compress: Dense;
    /** Applied after dense1 and dense2, each then LayerNorm */
    readonly activation: Activation;
    readonly dense1: Dense;
    readonly ln1: LayerNorm;
    /** outputs is heads × the generator's inputs */
    readonly dense2: Dense;
    readonly ln2: LayerNorm;
  };
  readonly out: Dense;
  readonly attentionAlpha: number;
  readonly ln1: LayerNorm;
  readonly ffn: FfnWeights;
}

export interface AttentionNetworkWeights {
  readonly embedding: number;
  readonly heads: number;
  readonly encoders: readonly EncoderWeights[];
  /**
   * Channels appended to each square's planes before the input embedding: a fixed [64 × channels] table (PE_MAP), or
   * computed per position by a dense layer over the first 12 planes of every square, [64 · 12] → [64 · channels] (PE_DENSE)
   */
  readonly position: { readonly kind: 'table'; readonly table: Float32Array } | { readonly kind: 'dense'; readonly dense: Dense };
  readonly positionChannels: number;
  /** Mish; PE_DENSE then applies inputLn */
  readonly inputEmbedding: Dense;
  readonly inputLn: LayerNorm | undefined;
  readonly gateMul: Float32Array;
  readonly gateAdd: Float32Array;
  /** PE_DENSE only: an FFN after the gates */
  readonly inputFfn: FfnWeights | undefined;
  /** Shared by every encoder */
  readonly smolgenGenerator: Dense;
  readonly policy: {
    readonly dense1: Dense;
    /** Columns [Q | K] */
    readonly qk: Dense;
    readonly scale: number;
    readonly promotion: Float32Array;
    /** Each of the 1858 outputs' index among the raw attention logits */
    readonly mapping: Int32Array;
  };
  readonly value: { readonly embed: Dense; readonly dense1: Dense; readonly dense2: Dense };
  readonly movesLeft: { readonly embed: Dense; readonly dense1: Dense; readonly dense2: Dense };
}

/** 64 × 64 from-to pairs, then 8 × 24 promotions */
export const LC0_RAW_POLICY_SIZE = 64 * 64 + 3 * 64;

export function readAttentionNetwork(bytes: Uint8Array): AttentionNetworkWeights {
  return attentionNetworkFromOnnx(readOnnxModel(bytes));
}

export function attentionNetworkFromOnnx(model: OnnxModel): AttentionNetworkWeights {
  const nodes = new Map(model.nodes.map((node) => [node.name, node]));
  const fail = (detail: string): never => {
    throw new Error(`Not a supported lc0 attention-body network: ${detail}`);
  };

  const tensor = (name: string, dims?: readonly number[]): OnnxTensor => {
    const t = model.initializers.get(name) ?? fail(`initializer ${name} is missing`);
    if (dims !== undefined && (t.dims.length !== dims.length || t.dims.some((d, i) => d !== dims[i]))) {
      fail(`initializer ${name} has dims [${t.dims.join(', ')}], expected [${dims.join(', ')}]`);
    }
    return t;
  };
  const floats = (name: string, dims?: readonly number[]): Float32Array => {
    const data = tensor(name, dims).data;
    return data instanceof Float32Array ? data : fail(`initializer ${name} is not float32`);
  };
  const ints = (name: string, dims?: readonly number[]): Int32Array => {
    const data = tensor(name, dims).data;
    return data instanceof Int32Array ? data : fail(`initializer ${name} is not an integer tensor`);
  };
  const scalar = (name: string): number => floats(name, [1])[0]!;
  // lc0 leaves out a multiplication by 1
  const alpha = (name: string): number => (model.initializers.has(`${name}/w`) ? scalar(`${name}/w`) : 1);
  const dense = (weightName: string, biasName: string | undefined, inputs: number, outputs?: number): Dense => {
    const t = tensor(weightName);
    if (t.dims.length !== 2 || t.dims[0] !== inputs || (outputs !== undefined && t.dims[1] !== outputs)) {
      fail(`initializer ${weightName} has dims [${t.dims.join(', ')}], expected [${inputs}, ${outputs ?? 'any'}]`);
    }
    const n = t.dims[1]!;
    return { inputs, outputs: n, weights: floats(weightName), bias: biasName === undefined ? undefined : floats(biasName, [n]) };
  };
  const expectNode = (name: string, opType: string): void => {
    const node = nodes.get(name);
    if (node?.opType !== opType) fail(`node ${name} should be ${opType}, found ${node?.opType ?? 'nothing'}`);
  };
  const layerNorm = (name: string, size: number): LayerNorm => {
    expectNode(name, 'LayerNormalization');
    const epsilon = nodes.get(name)!.attributes.get('epsilon') ?? 1e-5;
    return { gamma: floats(`${name}/w/scale`, [size]), beta: floats(`${name}/w/bias`, [size]), epsilon };
  };
  // The nodes lc0's MakeActivation emits under prefix; none emits nothing
  const activation = (prefix: string): Activation => {
    if (nodes.get(`${prefix}/mish`)?.opType === 'Mul') return mish(prefix), 'mish';
    if (nodes.get(`${prefix}/swish`)?.opType === 'Mul') return expectNode(`${prefix}/swish/sigmoid`, 'Sigmoid'), 'swish';
    if (nodes.get(`${prefix}/sqrrelu/sqr`)?.opType === 'Mul') return expectNode(`${prefix}/sqrrelu/relu`, 'Relu'), 'sqrrelu';
    if (nodes.get(`${prefix}/relu`)?.opType === 'Relu') return 'relu';
    const other = model.nodes.find((node) => node.name.startsWith(`${prefix}/`) && !/\/[wb]$/.test(node.name));
    return other === undefined ? 'none' : fail(`node ${other.name} (${other.opType}) is an unsupported activation`);
  };
  const ffn = (prefix: string, size: number, lnName: string): FfnWeights => {
    const dense1 = dense(`${prefix}/ffn/dense1/w/w`, `${prefix}/ffn/dense1/b/w`, size);
    expectNode(`${prefix}/ffn/skip`, 'Add');
    return {
      dense1,
      activation: activation(`${prefix}/ffn/dense1`),
      dense2: dense(`${prefix}/ffn/dense2/w/w`, `${prefix}/ffn/dense2/b/w`, dense1.outputs, size),
      alpha: alpha(`${prefix}/ffn/alpha`),
      ln: layerNorm(lnName, size),
    };
  };
  const mish = (prefix: string): void => {
    expectNode(`${prefix}/mish/softplus`, 'Softplus');
    expectNode(`${prefix}/mish/tanh`, 'Tanh');
    expectNode(`${prefix}/mish`, 'Mul');
  };

  let position: AttentionNetworkWeights['position'];
  let positionChannels: number;
  if (model.initializers.has('/const/pos_encoding')) {
    const t = tensor('/const/pos_encoding');
    if (t.dims.length !== 3 || t.dims[0] !== 1 || t.dims[1] !== 64) {
      fail(`/const/pos_encoding has dims [${t.dims.join(', ')}], expected [1, 64, channels]`);
    }
    positionChannels = t.dims[2]!;
    position = { kind: 'table', table: floats('/const/pos_encoding') };
  } else {
    const inputs = 64 * LC0_DENSE_POSITION_PLANES;
    const preprocess = dense('/attn_body/embedding/preprocess/matmul/w', '/attn_body/embedding/preprocess/add/w', inputs);
    if (preprocess.outputs % 64 !== 0) fail(`the dense position encoding has ${preprocess.outputs} outputs, not 64 per square`);
    expectNode('/attn_body/embedding/slice', 'Slice');
    positionChannels = preprocess.outputs / 64;
    position = { kind: 'dense', dense: preprocess };
  }
  const inputEmbedding = dense('/attn_body/matmul/w', '/attn_body/add/w', LC0_INPUT_PLANES + positionChannels);
  const d = inputEmbedding.outputs;
  mish('/attn_body');
  const learned = position.kind === 'dense';
  const inputLn = learned ? layerNorm('/attn_body/ln', d) : undefined;
  const gateMul = floats('/ip_mul_gate/w', [64, d]);
  const gateAdd = floats('/ip_add_gate/w', [64, d]);
  const inputFfn = learned ? ffn('/attn_body', d, '/attn_body/ln2') : undefined;

  const mhaShape = ints('/const/encoder0/mha/shape', [4]);
  const heads = mhaShape[2]!;
  if (mhaShape[1] !== 64 || heads * mhaShape[3]! !== d) fail(`encoder0 splits ${d} channels as [${mhaShape.join(', ')}]`);
  // The attention kernel keeps a head's K and V for all 64 squares in 16 KB of workgroup memory, enough for 32 f32 channels
  if (mhaShape[3] !== LC0_HEAD_DEPTH) fail(`its heads are ${mhaShape[3]} channels deep, not ${LC0_HEAD_DEPTH}`);

  const generatorTensor = tensor('/const/smolgen_w');
  if (generatorTensor.dims.length !== 2 || generatorTensor.dims[1] !== 64 * 64) {
    fail(`/const/smolgen_w has dims [${generatorTensor.dims.join(', ')}], expected [hidden, 4096]`);
  }
  const smolgenGenerator = dense('/const/smolgen_w', undefined, generatorTensor.dims[0]!, 64 * 64);

  const encoders: EncoderWeights[] = [];
  for (let i = 0; model.initializers.has(`/encoder${i}/mha/Q/w/w`); i++) {
    const p = `/encoder${i}`;
    const q = dense(`${p}/mha/Q/w/w`, `${p}/mha/Q/b/w`, d, d);
    const k = dense(`${p}/mha/K/w/w`, `${p}/mha/K/b/w`, d, d);
    const v = dense(`${p}/mha/V/w/w`, `${p}/mha/V/b/w`, d, d);
    const compress = dense(`${p}/smolgen/compress/w`, undefined, d);
    const dense1 = dense(`${p}/smolgen/dense1/w/w`, `${p}/smolgen/dense1/b/w`, 64 * compress.outputs);
    const dense2 = dense(`${p}/smolgen/dense2/w/w`, `${p}/smolgen/dense2/b/w`, dense1.outputs, heads * smolgenGenerator.inputs);
    const smolgenActivation = activation(`${p}/smolgen/dense1`);
    if (activation(`${p}/smolgen/dense2`) !== smolgenActivation) fail(`${p} smolgen's two activations differ`);
    expectNode(`${p}/smolgen/smol_weight_gen`, 'MatMul');
    encoders.push({
      qkv: concatDense([q, k, v]),
      qkScale: scalar(`${p}/mha/QK/scale/w`),
      smolgen: {
        compress,
        activation: smolgenActivation,
        dense1,
        ln1: layerNorm(`${p}/smolgen/ln1`, dense1.outputs),
        dense2,
        ln2: layerNorm(`${p}/smolgen/ln2`, dense2.outputs),
      },
      out: dense(`${p}/mha/out/dense/w/w`, `${p}/mha/out/dense/b/w`, d, d),
      attentionAlpha: alpha(`${p}/alpha*input`),
      ln1: layerNorm(`${p}/ln1`, d),
      ffn: ffn(p, d, `${p}/ln2`),
    });
  }
  if (encoders.length === 0) fail('there are no encoder layers');

  const policyDense1 = dense('/policy/dense1/matmul/w', '/policy/dense1/add/w', d);
  mish('/policy/dense1');
  const pd = policyDense1.outputs;
  const policyQ = dense('/policy/Q/matmul/w', '/policy/Q/add/w', pd);
  const policyK = dense('/policy/K/matmul/w', '/policy/K/add/w', pd, policyQ.outputs);
  const mapping = ints('/const/mapping_table', [LC0_POLICY_SIZE]);
  if (mapping.some((index) => index < 0 || index >= LC0_RAW_POLICY_SIZE)) fail('/const/mapping_table has an out-of-range index');
  expectNode('/output/policy', 'Gather');

  const valueEmbed = dense('/value/embed/matmul/w', '/value/embed/add/w', d);
  const valueDense1 = dense('/value/dense1/matmul/w', '/value/dense1/add/w', 64 * valueEmbed.outputs);
  const valueDense2 = dense('/value/dense2/matmul/w', '/value/dense2/add/w', valueDense1.outputs, 3);
  mish('/value/embed');
  mish('/value/dense1');
  expectNode('/output/wdl', 'Softmax');

  const mlhEmbed = dense('/mlh/embed/matmul/w', '/mlh/embed/add/w', d);
  const mlhDense1 = dense('/mlh/dense1/matmul/w', '/mlh/dense1/add/w', 64 * mlhEmbed.outputs);
  const mlhDense2 = dense('/mlh/dense2/matmul/w', '/mlh/dense2/add/w', mlhDense1.outputs, 1);
  mish('/mlh/embed');
  mish('/mlh/dense1');
  expectNode('/output/mlh', 'Relu');

  return {
    embedding: d,
    heads,
    encoders,
    position,
    positionChannels,
    inputEmbedding,
    inputLn,
    gateMul,
    gateAdd,
    inputFfn,
    smolgenGenerator,
    policy: {
      dense1: policyDense1,
      qk: concatDense([policyQ, policyK]),
      scale: scalar('/policy/scale/w'),
      promotion: floats('/policy/promotion/matmul/w', [policyQ.outputs, 4]),
      mapping,
    },
    value: { embed: valueEmbed, dense1: valueDense1, dense2: valueDense2 },
    movesLeft: { embed: mlhEmbed, dense1: mlhDense1, dense2: mlhDense2 },
  };
}

/** Same-input dense layers side by side, so one matmul computes them all */
function concatDense(parts: readonly Dense[]): Dense {
  const inputs = parts[0]!.inputs;
  const outputs = parts.reduce((total, part) => total + part.outputs, 0);
  const weights = new Float32Array(inputs * outputs);
  const bias = new Float32Array(outputs);
  let column = 0;
  for (const part of parts) {
    for (let r = 0; r < inputs; r++) {
      weights.set(part.weights.subarray(r * part.outputs, (r + 1) * part.outputs), r * outputs + column);
    }
    if (part.bias !== undefined) bias.set(part.bias, column);
    column += part.outputs;
  }
  return { inputs, outputs, weights, bias };
}
