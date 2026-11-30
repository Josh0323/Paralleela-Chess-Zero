/**
 * The weights of an lc0 attention-body network (T1, BT3, BT4 style), read from a model converted with `lc0 leela2onnx`
 *
 * leela2onnx gives every node and initializer a stable name, so the weights are found by name rather than by walking the graph
 * The architecture is fixed by this code, and the graph is checked to match it: the activation of every layer, the
 * multiplicative-additive input gating, smolgen, post-LayerNorm encoders with residual scaling, attention policy with
 * promotion offsets, WDL value, and a moves-left head. A network built differently fails here instead of computing nonsense
 *
 * Every dense layer's matrix is row-major [inputs × outputs], so y = x · W + b, as in the ONNX MatMul
 */

import { Lc0Error } from './errors.js';
import { LC0_INPUT_PLANES } from './encoding.js';
import { readOnnxModel, type OnnxModel, type OnnxTensor } from './onnx.js';
import { LC0_POLICY_SIZE } from './policy.js';

export interface Dense {
  readonly inputs: number;
  readonly outputs: number;
  /** inputs × outputs, row-major */
  readonly weights: Float32Array;
  /** outputs values, or undefined for a layer without bias */
  readonly bias: Float32Array | undefined;
}

export interface LayerNorm {
  readonly gamma: Float32Array;
  readonly beta: Float32Array;
  readonly epsilon: number;
}

export interface EncoderWeights {
  /** Q, K and V projections side by side: outputs is 3 × embedding, columns [Q | K | V] */
  readonly qkv: Dense;
  readonly qkScale: number;
  readonly smolgen: {
    /** Per-square compression, without bias */
    readonly compress: Dense;
    /** Swish then LayerNorm */
    readonly dense1: Dense;
    readonly ln1: LayerNorm;
    /** Swish then LayerNorm; outputs is heads × the generator's inputs */
    readonly dense2: Dense;
    readonly ln2: LayerNorm;
  };
  readonly out: Dense;
  /** The residual branch is scaled by alpha before the skip connection is added */
  readonly attentionAlpha: number;
  readonly ln1: LayerNorm;
  /** Squared ReLU */
  readonly ffn1: Dense;
  readonly ffn2: Dense;
  readonly ffnAlpha: number;
  readonly ln2: LayerNorm;
}

export interface AttentionNetworkWeights {
  readonly embedding: number;
  readonly heads: number;
  readonly encoders: readonly EncoderWeights[];
  /** 64 × positionChannels, appended to each square's 112 input planes */
  readonly positionEncoding: Float32Array;
  readonly positionChannels: number;
  /** (112 + positionChannels) → embedding, Mish */
  readonly inputEmbedding: Dense;
  /** 64 × embedding each: x · gateMul + gateAdd per square and channel */
  readonly gateMul: Float32Array;
  readonly gateAdd: Float32Array;
  /** Shared by every encoder: smolgen hidden → 64 × 64 attention logits per head, without bias */
  readonly smolgenGenerator: Dense;
  readonly policy: {
    /** Mish */
    readonly dense1: Dense;
    /** Q and K side by side: columns [Q | K] */
    readonly qk: Dense;
    readonly scale: number;
    /** Policy depth × 4, without bias */
    readonly promotion: Float32Array;
    /** For each of the 1858 outputs, its index among the 64 × 64 + 3 × 64 raw attention logits */
    readonly mapping: Int32Array;
  };
  /** embed (Mish) per square, then dense1 (Mish), then dense2 to W, D, L logits */
  readonly value: { readonly embed: Dense; readonly dense1: Dense; readonly dense2: Dense };
  /** embed (Mish) per square, then dense1 (Mish), then dense2 to one value, then ReLU */
  readonly movesLeft: { readonly embed: Dense; readonly dense1: Dense; readonly dense2: Dense };
}

/** Raw logits before the gather: 64 × 64 from-to pairs, then 8 × 24 promotions laid out as 3 × 64 */
export const LC0_RAW_POLICY_SIZE = 64 * 64 + 3 * 64;

/**
 * Reads an attention-body network from the bytes of its ONNX file
 *
 * @throws Lc0Error with code 'invalid-network' when the model cannot be parsed or is not an attention-body network this code implements
 */
export function readAttentionNetwork(bytes: Uint8Array): AttentionNetworkWeights {
  return attentionNetworkFromOnnx(readOnnxModel(bytes));
}

export function attentionNetworkFromOnnx(model: OnnxModel): AttentionNetworkWeights {
  const nodes = new Map(model.nodes.map((node) => [node.name, node]));
  const fail = (detail: string): never => {
    throw new Lc0Error('invalid-network', `Not a supported lc0 attention-body network: ${detail}`);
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
  const mish = (prefix: string): void => {
    expectNode(`${prefix}/mish/softplus`, 'Softplus');
    expectNode(`${prefix}/mish/tanh`, 'Tanh');
    expectNode(`${prefix}/mish`, 'Mul');
  };

  // Input embedding: planes per square, concatenated with a learned position encoding, then dense + Mish and gating
  const positionTensor = tensor('/const/pos_encoding');
  if (positionTensor.dims.length !== 3 || positionTensor.dims[0] !== 1 || positionTensor.dims[1] !== 64) {
    fail(`/const/pos_encoding has dims [${positionTensor.dims.join(', ')}], expected [1, 64, channels]`);
  }
  const positionChannels = positionTensor.dims[2]!;
  const inputEmbedding = dense('/attn_body/matmul/w', '/attn_body/add/w', LC0_INPUT_PLANES + positionChannels);
  const d = inputEmbedding.outputs;
  mish('/attn_body');
  const gateMul = floats('/ip_mul_gate/w', [64, d]);
  const gateAdd = floats('/ip_add_gate/w', [64, d]);

  const mhaShape = ints('/const/encoder0/mha/shape', [4]);
  const heads = mhaShape[2]!;
  if (mhaShape[1] !== 64 || heads * mhaShape[3]! !== d) fail(`encoder0 splits ${d} channels as [${mhaShape.join(', ')}]`);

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
    expectNode(`${p}/smolgen/dense1/swish/sigmoid`, 'Sigmoid');
    expectNode(`${p}/smolgen/dense2/swish/sigmoid`, 'Sigmoid');
    expectNode(`${p}/smolgen/smol_weight_gen`, 'MatMul');
    const ffn1 = dense(`${p}/ffn/dense1/w/w`, `${p}/ffn/dense1/b/w`, d);
    expectNode(`${p}/ffn/dense1/sqrrelu/relu`, 'Relu');
    expectNode(`${p}/ffn/dense1/sqrrelu/sqr`, 'Mul');
    encoders.push({
      qkv: concatDense([q, k, v]),
      qkScale: scalar(`${p}/mha/QK/scale/w`),
      smolgen: {
        compress,
        dense1,
        ln1: layerNorm(`${p}/smolgen/ln1`, dense1.outputs),
        dense2,
        ln2: layerNorm(`${p}/smolgen/ln2`, dense2.outputs),
      },
      out: dense(`${p}/mha/out/dense/w/w`, `${p}/mha/out/dense/b/w`, d, d),
      attentionAlpha: scalar(`${p}/alpha*input/w`),
      ln1: layerNorm(`${p}/ln1`, d),
      ffn1,
      ffn2: dense(`${p}/ffn/dense2/w/w`, `${p}/ffn/dense2/b/w`, ffn1.outputs, d),
      ffnAlpha: scalar(`${p}/ffn/alpha/w`),
      ln2: layerNorm(`${p}/ln2`, d),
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
    positionEncoding: positionTensor.data instanceof Float32Array ? positionTensor.data : fail('/const/pos_encoding is not float32'),
    positionChannels,
    inputEmbedding,
    gateMul,
    gateAdd,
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

/** Dense layers with the same inputs, side by side in one matrix, so one matmul computes them all */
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
