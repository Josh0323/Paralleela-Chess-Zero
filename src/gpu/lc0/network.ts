// Hand-written WebGPU lc0 attention-body network. A forward pass is one compute pass, and runResident() keeps its inputs
// and outputs on the GPU. Calls are serialized, since they share the activation buffers

import {
  LC0_DENSE_POSITION_PLANES,
  type Activation,
  type AttentionNetworkWeights,
  type Dense,
  type FfnWeights,
  type LayerNorm,
} from '../../engine/lc0/attention-weights.js';
import { LC0_INPUT_PLANES, LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import type { Lc0Network, Lc0NetworkOutput } from '../../engine/lc0/network.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import { BUFFER_USAGE, MAP_MODE_READ, f32Bits, maxStorageBytes, withErrorScopes } from '../device.js';
import { toHalf } from './half.js';
import attentionWgsl from './attention.wgsl?raw';
import headsWgsl from './heads.wgsl?raw';
import inputWgsl from './input.wgsl?raw';
import layerNormWgsl from './layer-norm.wgsl?raw';
import matmulWgsl from './matmul.wgsl?raw';

/** 'f16': f16 weights and activations, with each matmul K tile summed in f16 and added into f32 */
export type Precision = 'f32' | 'f16';
export const F32: Precision = 'f32';
export const F16_MIXED: Precision = 'f16';

export interface WebGpuLc0NetworkOptions {
  /** Default 64; larger batches grow the buffers */
  readonly initialCapacity?: number;
  /** Default F32; f16 needs a device with 'shader-f16' */
  readonly precision?: Precision;
  /** Split-K and the skinny tiling, default on; off is for benchmarks */
  readonly splitK?: boolean;
  readonly skinny?: boolean;
}

/** Output buffer layout: all policies, then all WDLs, then all moves-left */
const OUTPUTS_PER_POSITION = LC0_POLICY_SIZE + 3 + 1;
const PARAMS_BYTES = 32;

const TILE = { m: 64, n: 64, k: 16 };
const SKINNY_TILE = { m: 8, n: 128, k: 16 };
const SKINNY_MAX_ROWS = 32;

// matmul.wgsl's ACTIVATION and EPILOGUE values
const ACTIVATIONS: Record<Activation, number> = { none: 0, mish: 1, swish: 2, sqrrelu: 3, relu: 4 };
const RESIDUAL = 1;
const GATE = 2;

const PARTIALS_FLOATS = 1 << 21;
/** Matmuls with fewer threads than this are split along K (about four workgroups per core on an 8-core M2) */
const SPLIT_TARGET_THREADS = 32 * 256;
const MIN_SPLIT_K = 128;

interface Dispatch {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly workgroups: readonly [number, number, number];
}

/** Splits along K only when the output tiles alone cannot fill the GPU */
function splitPlan(m: number, n: number, k: number, tile: typeof TILE): { readonly splits: number; readonly chunk: number } {
  const threads = Math.ceil(m / tile.m) * Math.ceil(n / tile.n) * (tile.m / 4) * (tile.n / 4);
  const wanted = Math.min(Math.ceil(SPLIT_TARGET_THREADS / threads), Math.floor(k / MIN_SPLIT_K), Math.floor(PARTIALS_FLOATS / (m * n)));
  if (wanted <= 1) return { splits: 1, chunk: k };
  const chunk = Math.ceil(k / wanted / tile.k) * tile.k;
  return { splits: Math.ceil(k / chunk), chunk };
}

/** n workgroups, as a 2D grid past the 65535 per-dimension limit */
function grid(n: number): readonly [number, number, number] {
  return n <= 65535 ? [Math.max(n, 1), 1, 1] : [65535, Math.ceil(n / 65535), 1];
}

function maxFfn(w: AttentionNetworkWeights): number {
  return Math.max(...w.encoders.map((e) => e.ffn.dense1.outputs), w.inputFfn?.dense1.outputs ?? 0);
}

function allocate(device: GPUDevice, w: AttentionNetworkWeights, capacity: number, elementBytes: number) {
  const buffers: GPUBuffer[] = [];
  const storage = (label: string, values: number, bytes = elementBytes): GPUBuffer => {
    const size = Math.max(16, Math.ceil((values * bytes) / 16) * 16);
    const buffer = device.createBuffer({ label, size, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST });
    buffers.push(buffer);
    return buffer;
  };
  const staging = device.createBuffer({ label: 'output staging', size: capacity * OUTPUTS_PER_POSITION * 4, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
  buffers.push(staging);
  const rows = capacity * 64;
  const d = w.embedding;
  const smolgen = w.encoders[0]!.smolgen;
  const learned = w.position.kind === 'dense';
  return {
    capacity,
    buffers,
    staging,
    input: storage('input planes', capacity * LC0_INPUT_SIZE, 4),
    positionIn: learned ? storage('position encoding input', rows * LC0_DENSE_POSITION_PLANES) : undefined,
    positionOut: learned ? storage('position encoding', rows * w.positionChannels) : undefined,
    embedIn: storage('embedding input', rows * w.inputEmbedding.inputs),
    x: storage('residual stream', rows * d),
    y: storage('post-attention', rows * d),
    qkv: storage('qkv', rows * Math.max(3 * d, w.policy.qk.outputs)),
    attention: storage('attention out', rows * Math.max(d, w.policy.dense1.outputs)),
    hidden: storage('ffn hidden', rows * maxFfn(w)),
    smolCompressed: storage('smolgen compressed', capacity * smolgen.dense1.inputs),
    smolHidden: storage('smolgen hidden', capacity * smolgen.dense1.outputs),
    smolGenInput: storage('smolgen generator input', capacity * smolgen.dense2.outputs),
    smolLogits: storage('smolgen logits', capacity * w.heads * 64 * 64),
    valueEmbed: storage('value embed', rows * w.value.embed.outputs),
    valueHidden: storage('value hidden', capacity * w.value.dense1.outputs),
    mlhEmbed: storage('mlh embed', rows * w.movesLeft.embed.outputs),
    mlhHidden: storage('mlh hidden', capacity * w.movesLeft.dense1.outputs),
    partials: storage('split-k partials', PARTIALS_FLOATS, 4),
    output: storage('outputs', capacity * OUTPUTS_PER_POSITION, 4),
    residentPolicy: storage('resident policy', capacity * LC0_POLICY_SIZE, 4),
    residentWdl: storage('resident wdl', capacity * 3, 4),
  };
}

type Activations = ReturnType<typeof allocate>;

/** The caller keeps ownership of the device; dispose() frees only this network's buffers */
export async function createWebGpuLc0Network(
  device: GPUDevice,
  weights: AttentionNetworkWeights,
  options: WebGpuLc0NetworkOptions = {},
): Promise<WebGpuLc0Network> {
  const network = new WebGpuLc0Network(device, weights, options);
  await network.reserve(options.initialCapacity ?? 64);
  return network;
}

export class WebGpuLc0Network implements Lc0Network {
  readonly #device: GPUDevice;
  readonly #weights: AttentionNetworkWeights;
  readonly #precision: Precision;
  readonly #splitK: boolean;
  readonly #skinny: boolean;
  readonly #uploads = new Map<Float32Array | Int32Array, GPUBuffer>();
  readonly #zeroBuffers = new Map<number, GPUBuffer>();
  readonly #modules = new Map<string, GPUShaderModule>();
  readonly #pipelines = new Map<string, GPUComputePipeline>();
  #activations: Activations | undefined;
  // Recorded on the first run at each batch size, for the current activations
  readonly #passes = new Map<number, { readonly params: GPUBuffer; readonly dispatches: readonly Dispatch[] }>();
  #queue: Promise<unknown> = Promise.resolve();
  #disposed = false;

  constructor(device: GPUDevice, weights: AttentionNetworkWeights, options: WebGpuLc0NetworkOptions = {}) {
    const precision = options.precision ?? F32;
    if (precision === 'f16' && !device.features.has('shader-f16')) {
      throw new Error("f16 precision needs a device created with the 'shader-f16' feature");
    }
    const d = weights.embedding;
    if (d % 4 !== 0 || (d / weights.heads) % 4 !== 0) throw new Error(`Unsupported attention shape: ${d} channels in ${weights.heads} heads`);
    this.#device = device;
    this.#weights = weights;
    this.#precision = precision;
    this.#splitK = options.splitK ?? true;
    this.#skinny = options.skinny ?? true;
  }

  get capacity(): number {
    return this.#activations?.capacity ?? 0;
  }

  async reserve(positions: number): Promise<void> {
    if (this.#activations !== undefined && this.#activations.capacity >= positions) return;
    const limit = this.#maxCapacity();
    if (positions > limit) {
      throw new Error(`A batch of ${positions} positions exceeds this device's buffer limits (at most ${limit})`);
    }
    const capacity = Math.min(Math.max(positions, 2 * (this.#activations?.capacity ?? 0)), limit);
    this.#freeActivations();
    const bytes = this.#precision === 'f16' ? 2 : 4;
    this.#activations = await withErrorScopes(this.#device, 'lc0 activation allocation', () => allocate(this.#device, this.#weights, capacity, bytes));
  }

  run(planes: Float32Array, batch: number): Promise<Lc0NetworkOutput> {
    const result = this.#queue.then(() => this.#run(planes, batch));
    this.#queue = result.catch(() => undefined);
    return result;
  }

  /** The returned buffers are valid until the next run; planes needs COPY_SRC usage */
  runResident(planes: GPUBuffer, batch: number): Promise<{ readonly policy: GPUBuffer; readonly wdl: GPUBuffer }> {
    const result = this.#queue.then(() => this.#runResident(planes, batch));
    this.#queue = result.catch(() => undefined);
    return result;
  }

  async dispose(): Promise<void> {
    await this.#queue;
    if (this.#disposed) return;
    this.#disposed = true;
    this.#freeActivations();
    for (const buffer of [...this.#uploads.values(), ...this.#zeroBuffers.values()]) buffer.destroy();
    this.#uploads.clear();
    this.#zeroBuffers.clear();
  }

  async #run(planes: Float32Array, batch: number): Promise<Lc0NetworkOutput> {
    if (this.#disposed) throw new Error('The network has been disposed');
    if (!Number.isInteger(batch) || batch < 1 || planes.length !== batch * LC0_INPUT_SIZE) {
      throw new Error(`Expected ${batch} × ${LC0_INPUT_SIZE} input values, got ${planes.length}`);
    }
    await this.reserve(batch);
    const act = this.#activations!;
    const bytes = batch * OUTPUTS_PER_POSITION * 4;
    await withErrorScopes(this.#device, 'lc0 network run', () => {
      this.#device.queue.writeBuffer(act.input, 0, planes);
      const encoder = this.#device.createCommandEncoder();
      this.#encode(encoder, batch);
      encoder.copyBufferToBuffer(act.output, 0, act.staging, 0, bytes);
      this.#device.queue.submit([encoder.finish()]);
    });
    await act.staging.mapAsync(MAP_MODE_READ, 0, bytes);
    const out = new Float32Array(act.staging.getMappedRange(0, bytes).slice(0));
    act.staging.unmap();
    const policyEnd = batch * LC0_POLICY_SIZE;
    return {
      policy: out.subarray(0, policyEnd),
      wdl: out.subarray(policyEnd, policyEnd + 3 * batch),
      movesLeft: out.subarray(policyEnd + 3 * batch, policyEnd + 4 * batch),
    };
  }

  async #runResident(planes: GPUBuffer, batch: number): Promise<{ readonly policy: GPUBuffer; readonly wdl: GPUBuffer }> {
    if (this.#disposed) throw new Error('The network has been disposed');
    const inputBytes = batch * LC0_INPUT_SIZE * 4;
    if (!Number.isInteger(batch) || batch < 1 || planes.size < inputBytes) {
      throw new Error(`Expected a planes buffer of at least ${batch} × ${LC0_INPUT_SIZE} floats, got ${planes.size} bytes`);
    }
    await this.reserve(batch);
    const act = this.#activations!;
    const policyBytes = batch * LC0_POLICY_SIZE * 4;
    await withErrorScopes(this.#device, 'lc0 network run', () => {
      const encoder = this.#device.createCommandEncoder();
      encoder.copyBufferToBuffer(planes, 0, act.input, 0, inputBytes);
      this.#encode(encoder, batch);
      encoder.copyBufferToBuffer(act.output, 0, act.residentPolicy, 0, policyBytes);
      encoder.copyBufferToBuffer(act.output, policyBytes, act.residentWdl, 0, batch * 3 * 4);
      this.#device.queue.submit([encoder.finish()]);
    });
    return { policy: act.residentPolicy, wdl: act.residentWdl };
  }

  #encode(encoder: GPUCommandEncoder, batch: number): void {
    let recorded = this.#passes.get(batch);
    if (recorded === undefined) {
      recorded = this.#record(batch);
      this.#passes.set(batch, recorded);
    }
    const pass = encoder.beginComputePass();
    for (const { pipeline, bindGroup, workgroups } of recorded.dispatches) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(...workgroups);
    }
    pass.end();
  }

  // Every dispatch of a forward pass at this batch size; one uniform buffer holds all their Params
  #record(batch: number): { readonly params: GPUBuffer; readonly dispatches: readonly Dispatch[] } {
    const device = this.#device;
    const w = this.#weights;
    const act = this.#activations!;
    const types = this.#precision === 'f16' ? 'enable f16;\nalias S = f16;\n' : 'alias S = f32;\n';
    const kernels: {
      readonly pipeline: GPUComputePipeline;
      readonly buffers: readonly (GPUBuffer | undefined)[];
      readonly params: readonly number[];
      readonly workgroups: readonly [number, number, number];
    }[] = [];
    // buffers[i] is bound at binding i + 1; params are u32 words
    const kernel = (
      code: string,
      entryPoint: string,
      constants: Readonly<Record<string, number>>,
      buffers: readonly (GPUBuffer | undefined)[],
      params: readonly number[],
      workgroups: readonly [number, number, number],
    ): void => {
      kernels.push({ pipeline: this.#pipeline(types + code, entryPoint, constants), buffers, params, workgroups });
    };
    const unused = this.#zeros(4);
    const bias = (dense: Dense): GPUBuffer => (dense.bias === undefined ? this.#zeros(dense.outputs) : this.#upload(dense.bias));

    // rowsPer: rows of A per position, 64 for per-square layers, 1 for per-position ones and the head count for the smolgen generator
    const matmul = (
      a: GPUBuffer,
      dense: Dense,
      c: GPUBuffer,
      rowsPer: number,
      activation: Activation,
      epilogue?: { readonly residual: GPUBuffer; readonly alpha: number } | 'gate',
    ): void => {
      if (dense.inputs % 4 !== 0 || dense.outputs % 4 !== 0) {
        throw new Error(`The matmul kernel needs inputs and outputs divisible by 4, got ${dense.inputs} × ${dense.outputs}`);
      }
      const m = batch * rowsPer;
      const tile = this.#skinny && m <= SKINNY_MAX_ROWS ? SKINNY_TILE : TILE;
      const { splits, chunk } = this.#splitK ? splitPlan(m, dense.outputs, dense.inputs, tile) : { splits: 1, chunk: dense.inputs };
      const gate = epilogue === 'gate';
      const skip = typeof epilogue === 'object' ? epilogue : undefined;
      const finish = { ACTIVATION: ACTIVATIONS[activation], EPILOGUE: gate ? GATE : skip === undefined ? 0 : RESIDUAL };
      const tiling = { MIXED: this.#precision === 'f16' ? 1 : 0, TILE_M: tile.m, TILE_N: tile.n, TILE_K: tile.k };
      const gateMul = gate ? this.#upload(w.gateMul) : unused;
      const gateAdd = gate ? this.#upload(w.gateAdd) : unused;
      const buffers = [a, this.#upload(dense.weights), bias(dense), c, skip?.residual ?? unused, gateMul, gateAdd, act.partials];
      const params = [m, dense.outputs, dense.inputs, chunk, f32Bits(skip?.alpha ?? 1)];
      const tiles = [Math.ceil(dense.outputs / tile.n), Math.ceil(m / tile.m)] as const;
      if (splits === 1) {
        kernel(matmulWgsl, 'matmul', { ...finish, ...tiling }, buffers, params, [...tiles, 1]);
      } else {
        kernel(matmulWgsl, 'matmul', { ...tiling, SPLIT: 1 }, buffers, params, [...tiles, splits]);
        kernel(matmulWgsl, 'matmul_reduce', finish, [undefined, undefined, ...buffers.slice(2)], params, grid(Math.ceil((m * dense.outputs) / 4 / 256)));
      }
    };
    const layerNorm = (x: GPUBuffer, ln: LayerNorm, rowsPer: number, gate = false): void => {
      const rows = batch * rowsPer;
      const g = gate ? [this.#upload(w.gateMul), this.#upload(w.gateAdd)] : [unused, unused];
      kernel(layerNormWgsl, 'layer_norm', { GATE: gate ? 1 : 0 }, [x, this.#upload(ln.gamma), this.#upload(ln.beta), ...g], [rows, ln.gamma.length, f32Bits(ln.epsilon)], grid(rows));
    };
    // dense1: a → hidden; dense2: hidden → b, plus a; then LayerNorm on b
    const ffn = (a: GPUBuffer, b: GPUBuffer, f: FfnWeights): void => {
      matmul(a, f.dense1, act.hidden, 64, f.activation);
      matmul(act.hidden, f.dense2, b, 64, 'none', { residual: a, alpha: f.alpha });
      layerNorm(b, f.ln, 64);
    };

    if (w.position.kind === 'dense') {
      const slice = { PLANES: LC0_INPUT_PLANES, SLICE: LC0_DENSE_POSITION_PLANES };
      kernel(inputWgsl, 'plane_slice', slice, [act.input, undefined, act.positionIn], [batch], grid(Math.ceil((batch * 64 * LC0_DENSE_POSITION_PLANES) / 256)));
      matmul(act.positionIn!, w.position.dense, act.positionOut!, 1, 'none');
    }
    const position = w.position.kind === 'table' ? this.#upload(w.position.table) : act.positionOut;
    const embed = { PLANES: LC0_INPUT_PLANES, POSITION_CHANNELS: w.positionChannels, PER_POSITION: w.position.kind === 'dense' ? 1 : 0 };
    kernel(inputWgsl, 'embed_input', embed, [act.input, position, act.embedIn], [batch], grid(Math.ceil((batch * 64 * w.inputEmbedding.inputs) / 256)));
    if (w.inputLn === undefined) {
      matmul(act.embedIn, w.inputEmbedding, act.x, 64, 'mish', 'gate');
    } else {
      // PE_DENSE: LayerNorm before the gates, then an FFN that ends in x
      matmul(act.embedIn, w.inputEmbedding, act.y, 64, 'mish');
      layerNorm(act.y, w.inputLn, 64, true);
      ffn(act.y, act.x, w.inputFfn!);
    }

    // Encoders: x → (attention + skip, LN) → y → (FFN + skip, LN) → x
    const attentionCode = `const D4 = ${w.embedding / w.heads / 4}u;\n${attentionWgsl}`;
    for (const e of w.encoders) {
      matmul(act.x, e.qkv, act.qkv, 64, 'none');
      matmul(act.x, e.smolgen.compress, act.smolCompressed, 64, 'none');
      matmul(act.smolCompressed, e.smolgen.dense1, act.smolHidden, 1, e.smolgen.activation);
      layerNorm(act.smolHidden, e.smolgen.ln1, 1);
      matmul(act.smolHidden, e.smolgen.dense2, act.smolGenInput, 1, e.smolgen.activation);
      layerNorm(act.smolGenInput, e.smolgen.ln2, 1);
      matmul(act.smolGenInput, w.smolgenGenerator, act.smolLogits, w.heads, 'none');
      kernel(attentionCode, 'attention', { HEADS: w.heads }, [act.qkv, act.smolLogits, act.attention], [f32Bits(e.qkScale)], [w.heads, batch, 1]);
      matmul(act.attention, e.out, act.y, 64, 'none', { residual: act.x, alpha: e.attentionAlpha });
      layerNorm(act.y, e.ln1, 64);
      ffn(act.y, act.x, e.ffn);
    }

    matmul(act.x, w.policy.dense1, act.attention, 64, 'mish');
    matmul(act.attention, w.policy.qk, act.qkv, 64, 'none');
    kernel(
      headsWgsl,
      'policy_logits',
      { POLICY_SIZE: LC0_POLICY_SIZE, DEPTH: w.policy.dense1.outputs },
      [act.output, act.qkv, this.#upload(w.policy.promotion), this.#upload(w.policy.mapping)],
      [batch, f32Bits(w.policy.scale)],
      grid(Math.ceil((batch * LC0_POLICY_SIZE) / 256)),
    );
    matmul(act.x, w.value.embed, act.valueEmbed, 64, 'mish');
    matmul(act.valueEmbed, w.value.dense1, act.valueHidden, 1, 'mish');
    matmul(act.x, w.movesLeft.embed, act.mlhEmbed, 64, 'mish');
    matmul(act.mlhEmbed, w.movesLeft.dense1, act.mlhHidden, 1, 'mish');
    kernel(
      headsWgsl,
      'value_outputs',
      { POLICY_SIZE: LC0_POLICY_SIZE, VALUE_HIDDEN: w.value.dense1.outputs, MOVES_LEFT_HIDDEN: w.movesLeft.dense1.outputs },
      [
        act.output,
        undefined,
        undefined,
        undefined,
        act.valueHidden,
        this.#upload(w.value.dense2.weights),
        bias(w.value.dense2),
        act.mlhHidden,
        this.#upload(w.movesLeft.dense2.weights),
        bias(w.movesLeft.dense2),
      ],
      [batch],
      [Math.ceil(batch / 64), 1, 1],
    );

    const stride = device.limits.minUniformBufferOffsetAlignment;
    const words = new Uint32Array((kernels.length * stride) / 4);
    kernels.forEach((k, i) => words.set(k.params, (i * stride) / 4));
    const params = device.createBuffer({ label: `lc0 params, batch ${batch}`, size: words.byteLength, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST });
    device.queue.writeBuffer(params, 0, words);
    const dispatches = kernels.map(({ pipeline, buffers, workgroups }, i) => {
      const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: params, offset: i * stride, size: PARAMS_BYTES } }];
      buffers.forEach((buffer, j) => {
        if (buffer !== undefined) entries.push({ binding: j + 1, resource: { buffer } });
      });
      return { pipeline, bindGroup: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }), workgroups };
    });
    return { params, dispatches };
  }

  #maxCapacity(): number {
    const w = this.#weights;
    const bytes = this.#precision === 'f16' ? 2 : 4;
    const perPosition = Math.max(w.heads * 64 * 64 * bytes, 64 * Math.max(maxFfn(w), w.inputEmbedding.inputs, 3 * w.embedding) * bytes, LC0_INPUT_SIZE * 4);
    return Math.floor(maxStorageBytes(this.#device.limits) / perPosition);
  }

  #freeActivations(): void {
    for (const buffer of this.#activations?.buffers ?? []) buffer.destroy();
    for (const pass of this.#passes.values()) pass.params.destroy();
    this.#activations = undefined;
    this.#passes.clear();
  }

  #pipeline(code: string, entryPoint: string, constants: Readonly<Record<string, number>>): GPUComputePipeline {
    const key = `${entryPoint} ${JSON.stringify(constants)}\n${code}`;
    let pipeline = this.#pipelines.get(key);
    if (pipeline === undefined) {
      let module = this.#modules.get(code);
      if (module === undefined) {
        module = this.#device.createShaderModule({ code, label: entryPoint });
        this.#modules.set(code, module);
      }
      pipeline = this.#device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, constants }, label: entryPoint });
      this.#pipelines.set(key, pipeline);
    }
    return pipeline;
  }

  // Weights go to the GPU on first use, in the network's precision
  #upload(data: Float32Array | Int32Array): GPUBuffer {
    let buffer = this.#uploads.get(data);
    if (buffer === undefined) {
      const values = data instanceof Float32Array && this.#precision === 'f16' ? toHalf(data) : data;
      // writeBuffer needs a multiple of 4 bytes
      const bytes = new Uint8Array(Math.ceil(values.byteLength / 4) * 4);
      bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
      buffer = this.#device.createBuffer({ size: Math.max(16, bytes.byteLength), usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST });
      this.#device.queue.writeBuffer(buffer, 0, bytes);
      this.#uploads.set(data, buffer);
    }
    return buffer;
  }

  // Bound for a missing bias and for inputs a kernel never reads
  #zeros(floats: number): GPUBuffer {
    let buffer = this.#zeroBuffers.get(floats);
    if (buffer === undefined) {
      buffer = this.#device.createBuffer({ label: 'zeros', size: Math.max(16, floats * 4), usage: BUFFER_USAGE.STORAGE });
      this.#zeroBuffers.set(floats, buffer);
    }
    return buffer;
  }
}
