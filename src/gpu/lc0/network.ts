/**
 * A hand-written WebGPU implementation of an lc0 attention-body network, as an Lc0Network
 *
 * The weights are uploaded once. A forward pass is one compute pass of about 14 dispatches per encoder (kernels.wgsl.ts),
 * one copy of the outputs into a staging buffer, and one map: inputs and outputs are the only CPU ↔ GPU traffic
 *
 * Activation buffers are sized for a capacity in positions and grow (to the next power of two) when a larger batch arrives
 * Each dispatch has its own small uniform buffer holding its sizes; they are rewritten only when the batch size changes
 * Calls to run() are serialized, since they share the activation and staging buffers
 * runResident() is the same forward pass for a caller whose planes are already on this device (GpuPmcts): it reads them with a
 * GPU copy and leaves the policy logits and WDL in GPU buffers, so nothing crosses to the CPU
 */

import type { AttentionNetworkWeights, Dense, LayerNorm } from '../../engine/lc0/attention-weights.js';
import { LC0_INPUT_PLANES, LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { Lc0Error } from '../../engine/lc0/errors.js';
import type { Lc0Network, Lc0NetworkOutput } from '../../engine/lc0/network.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import { toHalf } from './half.js';
import {
  BUFFER_USAGE,
  MAP_MODE_READ,
  maxStorageBytes,
  withErrorScopes,
  type GpuBufferLike,
  type GpuComputePipelineLike,
  type GpuDeviceLike,
} from '../device.js';
import {
  F32,
  LINEAR_WORKGROUP,
  DEFAULT_TILING,
  attentionWgsl,
  embedInputWgsl,
  gridFor,
  headsWgsl,
  layerNormWgsl,
  matmulReduceWgsl,
  matmulWgsl,
  policyWgsl,
  type Activation,
  type MatmulTiling,
  type MatmulVariant,
  type Precision,
  storageBytes,
} from './kernels.wgsl.js';

export interface WebGpuLc0NetworkOptions {
  /** Positions the activation buffers are first sized for; larger batches grow them (default 64) */
  readonly initialCapacity?: number;
  /** Workgroup tiling of every matmul (default DEFAULT_TILING) */
  readonly tiling?: MatmulTiling;
  /**
   * Storage and accumulation types (default F32). Any f16 needs a device created with the 'shader-f16' feature
   * (acquireSelectionDevice's optionalFeatures)
   */
  readonly precision?: Precision;
}

/** GPU time of one dispatch, from timestamp queries */
export interface StepTiming {
  readonly label: string;
  readonly ms: number;
}

/** The timestamp-query parts of WebGPU that profile() uses, beyond GpuDeviceLike */
interface TimestampDeviceLike {
  readonly features: { has(name: string): boolean };
  createQuerySet(descriptor: { type: 'timestamp'; count: number }): { destroy(): void };
  createCommandEncoder(): {
    beginComputePass(descriptor: {
      timestampWrites: { querySet: unknown; beginningOfPassWriteIndex: number; endOfPassWriteIndex: number };
    }): ReturnType<ReturnType<GpuDeviceLike['createCommandEncoder']>['beginComputePass']>;
    resolveQuerySet(querySet: unknown, first: number, count: number, destination: GpuBufferLike, offset: number): void;
    copyBufferToBuffer(source: GpuBufferLike, sourceOffset: number, destination: GpuBufferLike, destinationOffset: number, size: number): void;
    finish(): unknown;
  };
}

/** Outputs per position in the output buffer: policy, then (for the whole batch) WDL, then moves left */
const OUTPUTS_PER_POSITION = LC0_POLICY_SIZE + 3 + 1;
const PARAMS_BYTES = 16;
const NO_DISPATCH: readonly [number, number, number] = [0, 0, 0];

/** Tiling for matmuls with few rows: 8 × 128 tiles of 64 threads, so W is streamed with little wasted work */
const SKINNY_TILING: MatmulTiling = { tileM: 8, tileN: 128, threadM: 4, threadN: 4, tileK: 16 };
const SKINNY_MAX_ROWS = 32;

/** Floats in the split-K partials buffer, which bounds splits × M × N */
const PARTIALS_FLOATS = 1 << 21;
/** A matmul with fewer threads than this is split along K: 32 workgroups of 256, about four per GPU core on an 8-core M2 */
const SPLIT_TARGET_THREADS = 32 * 256;
/** Each split keeps at least this much of K, so the partial sums stay worth their extra traffic */
const MIN_SPLIT_K = 128;

/**
 * How a matmul of M × K by K × N is split along K: splits workgroup layers of chunk K values each (chunk a multiple of tileK)
 * Splits only when the output tiles alone cannot fill the GPU, and never beyond the partials buffer
 */
export function splitPlan(m: number, n: number, k: number, tiling: MatmulTiling): { readonly splits: number; readonly chunk: number } {
  const threads = Math.ceil(m / tiling.tileM) * Math.ceil(n / tiling.tileN) * (tiling.tileM / tiling.threadM) * (tiling.tileN / tiling.threadN);
  const wanted = Math.min(Math.ceil(SPLIT_TARGET_THREADS / threads), Math.floor(k / MIN_SPLIT_K), Math.floor(PARTIALS_FLOATS / (m * n)));
  if (wanted <= 1) return { splits: 1, chunk: k };
  const chunk = Math.ceil(k / wanted / tiling.tileK) * tiling.tileK;
  return { splits: Math.ceil(k / chunk), chunk };
}

interface GpuDense {
  readonly inputs: number;
  readonly outputs: number;
  readonly weights: GpuBufferLike;
  readonly bias: GpuBufferLike | undefined;
}

interface GpuLayerNorm {
  readonly size: number;
  readonly gamma: GpuBufferLike;
  readonly beta: GpuBufferLike;
  readonly epsilon: number;
}

/** One dispatch of the forward pass */
interface Step {
  readonly label: string;
  readonly pipeline: GpuComputePipelineLike;
  readonly bindGroup: unknown;
  readonly params: GpuBufferLike;
  /** The 16-byte uniform for a batch of this many positions */
  readonly paramsFor: (batch: number) => ArrayBuffer;
  /** Workgroups in x, y and z; x = 0 skips the dispatch for that batch size */
  readonly gridFor: (batch: number) => readonly [number, number, number];
}

interface Activations {
  readonly capacity: number;
  readonly buffers: readonly GpuBufferLike[];
  readonly output: GpuBufferLike;
  readonly staging: GpuBufferLike;
  readonly input: GpuBufferLike;
  /** runResident's outputs: capacity × LC0_POLICY_SIZE logits and capacity × 3 WDL, as f32 */
  readonly residentPolicy: GpuBufferLike;
  readonly residentWdl: GpuBufferLike;
  readonly steps: readonly Step[];
}

/**
 * Uploads the weights and compiles the kernels
 *
 * The caller keeps ownership of the device; dispose() frees only this network's buffers
 *
 * @throws GpuSelectionError with code 'webgpu-error' when WebGPU reports an error while creating buffers or pipelines
 */
export async function createWebGpuLc0Network(
  device: GpuDeviceLike,
  weights: AttentionNetworkWeights,
  options: WebGpuLc0NetworkOptions = {},
): Promise<WebGpuLc0Network> {
  checkPrecision(device, options.precision ?? F32);
  const network = await withErrorScopes(device, 'lc0 network creation', () => new WebGpuLc0Network(device, weights, options.tiling, options.precision));
  await network.reserve(options.initialCapacity ?? 64);
  return network;
}

/** @throws Lc0Error with code 'invalid-option' when the precision uses f16 and the device lacks 'shader-f16' */
function checkPrecision(device: GpuDeviceLike, precision: Precision): void {
  if ((precision.storage === 'f16' || precision.accumulate !== 'f32') && device.features?.has('shader-f16') !== true) {
    throw new Lc0Error('invalid-option', "f16 precision needs a device created with the 'shader-f16' feature");
  }
}

export class WebGpuLc0Network implements Lc0Network {
  readonly #device: GpuDeviceLike;
  readonly #weights: AttentionNetworkWeights;
  readonly #weightBuffers: GpuBufferLike[] = [];
  readonly #pipelines = new Map<string, GpuComputePipelineLike>();
  readonly #gpu: {
    readonly position: GpuBufferLike;
    readonly inputEmbedding: GpuDense;
    readonly gateMul: GpuBufferLike;
    readonly gateAdd: GpuBufferLike;
    readonly generator: GpuDense;
    readonly encoders: readonly {
      readonly qkv: GpuDense;
      readonly qkScale: number;
      readonly compress: GpuDense;
      readonly smolDense1: GpuDense;
      readonly smolLn1: GpuLayerNorm;
      readonly smolDense2: GpuDense;
      readonly smolLn2: GpuLayerNorm;
      readonly out: GpuDense;
      readonly attentionAlpha: number;
      readonly ln1: GpuLayerNorm;
      readonly ffn1: GpuDense;
      readonly ffn2: GpuDense;
      readonly ffnAlpha: number;
      readonly ln2: GpuLayerNorm;
    }[];
    readonly policyDense1: GpuDense;
    readonly policyQk: GpuDense;
    readonly promotion: GpuBufferLike;
    readonly mapping: GpuBufferLike;
    readonly valueEmbed: GpuDense;
    readonly valueDense1: GpuDense;
    readonly valueDense2: GpuDense;
    readonly mlhEmbed: GpuDense;
    readonly mlhDense1: GpuDense;
    readonly mlhDense2: GpuDense;
  };
  #activations: Activations | undefined;
  readonly #tiling: MatmulTiling;
  readonly #precision: Precision;
  #paramsBatch = 0;
  #queue: Promise<unknown> = Promise.resolve();
  #disposed = false;

  /** Use createWebGpuLc0Network, which also checks for WebGPU errors */
  constructor(device: GpuDeviceLike, weights: AttentionNetworkWeights, tiling: MatmulTiling = DEFAULT_TILING, precision: Precision = F32) {
    this.#device = device;
    this.#tiling = tiling;
    this.#precision = precision;
    checkPrecision(device, precision);
    this.#weights = weights;
    const w = weights;
    this.#gpu = {
      position: this.#upload('position encoding', w.positionEncoding),
      inputEmbedding: this.#dense('input embedding', w.inputEmbedding),
      gateMul: this.#upload('gate mul', w.gateMul),
      gateAdd: this.#upload('gate add', w.gateAdd),
      generator: this.#dense('smolgen generator', w.smolgenGenerator),
      encoders: w.encoders.map((e, i) => ({
        qkv: this.#dense(`encoder${i} qkv`, e.qkv),
        qkScale: e.qkScale,
        compress: this.#dense(`encoder${i} smolgen compress`, e.smolgen.compress),
        smolDense1: this.#dense(`encoder${i} smolgen dense1`, e.smolgen.dense1),
        smolLn1: this.#layerNorm(`encoder${i} smolgen ln1`, e.smolgen.ln1),
        smolDense2: this.#dense(`encoder${i} smolgen dense2`, e.smolgen.dense2),
        smolLn2: this.#layerNorm(`encoder${i} smolgen ln2`, e.smolgen.ln2),
        out: this.#dense(`encoder${i} out`, e.out),
        attentionAlpha: e.attentionAlpha,
        ln1: this.#layerNorm(`encoder${i} ln1`, e.ln1),
        ffn1: this.#dense(`encoder${i} ffn1`, e.ffn1),
        ffn2: this.#dense(`encoder${i} ffn2`, e.ffn2),
        ffnAlpha: e.ffnAlpha,
        ln2: this.#layerNorm(`encoder${i} ln2`, e.ln2),
      })),
      policyDense1: this.#dense('policy dense1', w.policy.dense1),
      policyQk: this.#dense('policy qk', w.policy.qk),
      promotion: this.#upload('policy promotion', w.policy.promotion),
      mapping: this.#upload('policy mapping', w.policy.mapping),
      valueEmbed: this.#dense('value embed', w.value.embed),
      valueDense1: this.#dense('value dense1', w.value.dense1),
      valueDense2: this.#dense('value dense2', w.value.dense2),
      mlhEmbed: this.#dense('mlh embed', w.movesLeft.embed),
      mlhDense1: this.#dense('mlh dense1', w.movesLeft.dense1),
      mlhDense2: this.#dense('mlh dense2', w.movesLeft.dense2),
    };
  }

  /** Positions one run() can take without reallocating */
  get capacity(): number {
    return this.#activations?.capacity ?? 0;
  }

  /**
   * Sizes the activation buffers for at least this many positions
   *
   * @throws Lc0Error with code 'invalid-option' when that many positions exceed the device's buffer limits
   */
  async reserve(positions: number): Promise<void> {
    if (this.#activations !== undefined && this.#activations.capacity >= positions) return;
    const capacity = Math.max(positions, 2 * (this.#activations?.capacity ?? 0));
    const limit = this.#maxCapacity();
    if (positions > limit) {
      throw new Lc0Error('invalid-option', `A batch of ${positions} positions exceeds this device's buffer limits (at most ${limit})`);
    }
    this.#destroyActivations();
    this.#activations = await withErrorScopes(this.#device, 'lc0 activation allocation', () => this.#allocate(Math.min(capacity, limit)));
    this.#paramsBatch = 0;
  }

  run(planes: Float32Array, batch: number): Promise<Lc0NetworkOutput> {
    const result = this.#queue.then(() => this.#run(planes, batch));
    this.#queue = result.catch(() => undefined);
    return result;
  }

  /**
   * Runs one forward pass on batch × 112 × 8 × 8 f32 planes in a buffer of this device, without waiting for it or reading back
   *
   * The returned buffers hold the batch's policy logits and WDL once the GPU reaches the pass; they are this network's, valid until
   * its next run, and are read by work submitted after this call returns (the queue orders it after the pass)
   * The planes buffer needs COPY_SRC usage
   */
  runResident(planes: GpuBufferLike, batch: number): Promise<{ readonly policy: GpuBufferLike; readonly wdl: GpuBufferLike }> {
    const result = this.#queue.then(() => this.#runResident(planes, batch));
    this.#queue = result.catch(() => undefined);
    return result;
  }

  /**
   * Runs one forward pass with every dispatch in its own compute pass, timed with timestamp queries
   *
   * Separate passes add a little overhead per dispatch, so the sum is somewhat more than run() takes
   *
   * @throws Lc0Error with code 'invalid-option' when the device was not created with the 'timestamp-query' feature
   */
  profile(planes: Float32Array, batch: number): Promise<readonly StepTiming[]> {
    const result = this.#queue.then(() => this.#profile(planes, batch));
    this.#queue = result.catch(() => undefined);
    return result;
  }

  async dispose(): Promise<void> {
    await this.#queue;
    if (this.#disposed) return;
    this.#disposed = true;
    this.#destroyActivations();
    for (const buffer of this.#weightBuffers) buffer.destroy();
    this.#weightBuffers.length = 0;
  }

  async #run(planes: Float32Array, batch: number): Promise<Lc0NetworkOutput> {
    if (this.#disposed) throw new Lc0Error('invalid-option', 'The network has been disposed');
    if (!Number.isInteger(batch) || batch < 1 || planes.length !== batch * LC0_INPUT_SIZE) {
      throw new Lc0Error('invalid-option', `Expected ${batch} × ${LC0_INPUT_SIZE} input values, got ${planes.length}`);
    }
    await this.reserve(batch);
    const act = this.#activations!;
    const bytes = batch * OUTPUTS_PER_POSITION * 4;

    await this.#submit(batch, (encoder) => encoder.copyBufferToBuffer(act.output, 0, act.staging, 0, bytes), () => {
      this.#device.queue.writeBuffer(act.input, 0, new Uint8Array(planes.buffer, planes.byteOffset, planes.byteLength));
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

  async #runResident(planes: GpuBufferLike, batch: number): Promise<{ readonly policy: GpuBufferLike; readonly wdl: GpuBufferLike }> {
    if (this.#disposed) throw new Lc0Error('invalid-option', 'The network has been disposed');
    const inputBytes = batch * LC0_INPUT_SIZE * 4;
    if (!Number.isInteger(batch) || batch < 1 || planes.size < inputBytes) {
      throw new Lc0Error('invalid-option', `Expected a planes buffer of at least ${batch} × ${LC0_INPUT_SIZE} floats, got ${planes.size} bytes`);
    }
    await this.reserve(batch);
    const act = this.#activations!;
    const policyBytes = batch * LC0_POLICY_SIZE * 4;
    await this.#submit(batch, (encoder) => {
      encoder.copyBufferToBuffer(act.output, 0, act.residentPolicy, 0, policyBytes);
      encoder.copyBufferToBuffer(act.output, policyBytes, act.residentWdl, 0, batch * 3 * 4);
    }, (encoder) => encoder.copyBufferToBuffer(planes, 0, act.input, 0, inputBytes));
    return { policy: act.residentPolicy, wdl: act.residentWdl };
  }

  // One forward pass in one compute pass: load writes or copies the input, after copies the outputs out of act.output
  async #submit(
    batch: number,
    after: (encoder: ReturnType<GpuDeviceLike['createCommandEncoder']>) => void,
    load: (encoder: ReturnType<GpuDeviceLike['createCommandEncoder']>) => void,
  ): Promise<void> {
    const act = this.#activations!;
    const device = this.#device;
    await withErrorScopes(device, 'lc0 network run', () => {
      if (this.#paramsBatch !== batch) {
        for (const step of act.steps) device.queue.writeBuffer(step.params, 0, new Uint8Array(step.paramsFor(batch)));
        this.#paramsBatch = batch;
      }
      const encoder = device.createCommandEncoder();
      load(encoder);
      const pass = encoder.beginComputePass();
      for (const step of act.steps) {
        pass.setPipeline(step.pipeline);
        pass.setBindGroup(0, step.bindGroup);
        const [x, y, z] = step.gridFor(batch);
        if (x > 0) pass.dispatchWorkgroups(x, y, z);
      }
      pass.end();
      after(encoder);
      device.queue.submit([encoder.finish()]);
    });
  }

  async #profile(planes: Float32Array, batch: number): Promise<readonly StepTiming[]> {
    const device = this.#device;
    const timestamps = this.#device as unknown as TimestampDeviceLike;
    if (typeof timestamps.features?.has !== 'function' || !timestamps.features.has('timestamp-query')) {
      throw new Lc0Error('invalid-option', "profile() needs a device created with the 'timestamp-query' feature");
    }
    await this.#run(planes, batch);
    const steps = this.#activations!.steps;
    const count = 2 * steps.length;
    const querySet = timestamps.createQuerySet({ type: 'timestamp', count });
    const resolved = device.createBuffer({ size: count * 8, usage: BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC });
    const staging = device.createBuffer({ size: count * 8, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
    try {
      await withErrorScopes(device, 'lc0 network profile', () => {
        const encoder = timestamps.createCommandEncoder();
        steps.forEach((step, i) => {
          const pass = encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
          pass.setPipeline(step.pipeline);
          pass.setBindGroup(0, step.bindGroup);
          const [x, y, z] = step.gridFor(batch);
          if (x > 0) pass.dispatchWorkgroups(x, y, z);
          pass.end();
        });
        encoder.resolveQuerySet(querySet, 0, count, resolved, 0);
        encoder.copyBufferToBuffer(resolved, 0, staging, 0, count * 8);
        device.queue.submit([encoder.finish()]);
      });
      await staging.mapAsync(MAP_MODE_READ);
      const times = new BigUint64Array(staging.getMappedRange().slice(0));
      staging.unmap();
      return steps.map((step, i) => ({ label: step.label, ms: Number(times[2 * i + 1]! - times[2 * i]!) / 1e6 }));
    } finally {
      querySet.destroy();
      resolved.destroy();
      staging.destroy();
    }
  }

  /** The most positions whose largest activation buffer still fits one storage binding */
  #maxCapacity(): number {
    const w = this.#weights;
    const bytes = storageBytes(this.#precision);
    const perPosition = Math.max(
      w.heads * 64 * 64 * bytes, // smolgen attention logits
      64 * Math.max(...w.encoders.map((e) => e.ffn1.outputs), w.inputEmbedding.inputs, 3 * w.embedding) * bytes,
      LC0_INPUT_SIZE * 4,
    );
    return Math.floor(maxStorageBytes(this.#device.limits) / perPosition);
  }

  #allocate(capacity: number): Activations {
    const w = this.#weights;
    const g = this.#gpu;
    const d = w.embedding;
    const rows = capacity * 64;
    const buffers: GpuBufferLike[] = [];
    const precision = this.#precision;
    const elementBytes = storageBytes(precision);
    /** A buffer of values in the storage type, or in f32 when f32 is set */
    const storage = (label: string, values: number, f32 = false): GpuBufferLike => {
      const buffer = this.#device.createBuffer({
        label,
        size: Math.max(16, Math.ceil((values * (f32 ? 4 : elementBytes)) / 16) * 16),
        usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST,
      });
      buffers.push(buffer);
      return buffer;
    };
    const e0 = w.encoders[0]!.smolgen;
    const maxFfn = Math.max(...w.encoders.map((e) => e.ffn1.outputs));

    const input = storage('input planes', capacity * LC0_INPUT_SIZE, true);
    const embedIn = storage('embedding input', rows * w.inputEmbedding.inputs);
    const x = storage('residual stream', rows * d);
    const y = storage('post-attention', rows * d);
    const qkv = storage('qkv', rows * Math.max(3 * d, w.policy.qk.outputs));
    const attention = storage('attention out', rows * Math.max(d, w.policy.dense1.outputs));
    const hidden = storage('ffn hidden', rows * maxFfn);
    const smolCompressed = storage('smolgen compressed', capacity * e0.dense1.inputs);
    const smolHidden = storage('smolgen hidden', capacity * e0.dense1.outputs);
    const smolGenInput = storage('smolgen generator input', capacity * e0.dense2.outputs);
    const smolLogits = storage('smolgen logits', capacity * w.heads * 64 * 64);
    const valueEmbed = storage('value embed', rows * w.value.embed.outputs);
    const valueHidden = storage('value hidden', capacity * w.value.dense1.outputs);
    const mlhEmbed = storage('mlh embed', rows * w.movesLeft.embed.outputs);
    const mlhHidden = storage('mlh hidden', capacity * w.movesLeft.dense1.outputs);
    const output = storage('outputs', capacity * OUTPUTS_PER_POSITION, true);
    const partials = storage('split-k partials', PARTIALS_FLOATS, true);
    const tiling = this.#tiling;
    const staging = this.#device.createBuffer({
      label: 'output staging',
      size: capacity * OUTPUTS_PER_POSITION * 4,
      usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST,
    });
    buffers.push(staging);
    const residentPolicy = storage('resident policy', capacity * LC0_POLICY_SIZE, true);
    const residentWdl = storage('resident wdl', capacity * 3, true);

    const steps: Step[] = [];
    const params = (values: readonly (readonly ['u32' | 'f32', number])[]): ArrayBuffer => {
      const data = new ArrayBuffer(PARAMS_BYTES);
      const view = new DataView(data);
      values.forEach(([type, value], i) => (type === 'u32' ? view.setUint32(4 * i, value, true) : view.setFloat32(4 * i, value, true)));
      return data;
    };
    const step = (
      label: string,
      source: string,
      bindings: readonly (GpuBufferLike | undefined)[],
      paramsFor: Step['paramsFor'],
      grid: Step['gridFor'],
    ): void => {
      const pipeline = this.#pipeline(source);
      const uniform = this.#device.createBuffer({ label: `${label} params`, size: PARAMS_BYTES, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST });
      buffers.push(uniform);
      const entries = [{ binding: 0, resource: { buffer: uniform } }];
      bindings.forEach((buffer, i) => {
        if (buffer !== undefined) entries.push({ binding: i + 1, resource: { buffer } });
      });
      const bindGroup = this.#device.createBindGroup({ label, layout: pipeline.getBindGroupLayout(0), entries });
      steps.push({ label, pipeline, bindGroup, params: uniform, paramsFor, gridFor: grid });
    };

    /** rowsPer: rows of A per position (64 for per-square layers, 1 for per-position layers, heads for the smolgen generator) */
    const matmul = (
      label: string,
      a: GpuBufferLike,
      dense: GpuDense,
      c: GpuBufferLike,
      rowsPer: number,
      activation: Activation,
      epilogue: { readonly residual: GpuBufferLike; readonly alpha: number } | { readonly gate: true } | undefined = undefined,
    ): void => {
      if (dense.inputs % 4 !== 0 || dense.outputs % 4 !== 0) {
        throw new Lc0Error('invalid-network', `${label}: the matmul kernel needs inputs and outputs divisible by 4, got ${dense.inputs} × ${dense.outputs}`);
      }
      const variant: MatmulVariant = {
        activation,
        epilogue: epilogue === undefined ? 'none' : 'gate' in epilogue ? 'gate' : 'residual',
        bias: dense.bias !== undefined,
      };
      const alpha = epilogue !== undefined && 'alpha' in epilogue ? epilogue.alpha : 1;
      const extra = epilogue === undefined ? [] : 'gate' in epilogue ? [g.gateMul, g.gateAdd] : [epilogue.residual];
      // Per-square layers always have at least 64 rows; per-position layers (and the smolgen generator) can have very few,
      // so they also get a skinny tiling, used while M is at most SKINNY_MAX_ROWS
      const tilings = rowsPer < 64 ? [tiling, SKINNY_TILING] : [tiling];
      const choose = (batch: number): MatmulTiling => (tilings.length > 1 && batch * rowsPer <= SKINNY_MAX_ROWS ? SKINNY_TILING : tiling);
      for (const t of tilings) {
        const suffix = t === tiling ? '' : ' (skinny)';
        const plan = (batch: number) => splitPlan(batch * rowsPer, dense.outputs, dense.inputs, t);
        const active = (batch: number, split: boolean): boolean => choose(batch) === t && plan(batch).splits > 1 === split;
        const tiles = (batch: number): readonly [number, number] => [Math.ceil(dense.outputs / t.tileN), Math.ceil((batch * rowsPer) / t.tileM)];
        // For each batch size exactly one of these runs: the fused matmul, or the split pair, of the chosen tiling
        step(
          `${label}${suffix}`,
          matmulWgsl(variant, t, false, precision),
          [a, dense.weights, dense.bias, c, ...extra],
          (batch) => params([['u32', batch * rowsPer], ['u32', dense.outputs], ['u32', dense.inputs], ['f32', alpha]]),
          (batch) => (active(batch, false) ? [...tiles(batch), 1] : NO_DISPATCH),
        );
        step(
          `${label}${suffix} split-k`,
          matmulWgsl(variant, t, true, precision),
          [a, dense.weights, undefined, partials],
          (batch) => params([['u32', batch * rowsPer], ['u32', dense.outputs], ['u32', dense.inputs], ['u32', plan(batch).chunk]]),
          (batch) => (active(batch, true) ? [...tiles(batch), plan(batch).splits] : NO_DISPATCH),
        );
        step(
          `${label}${suffix} split-k reduce`,
          matmulReduceWgsl(variant, precision),
          [partials, undefined, dense.bias, c, ...extra],
          (batch) => params([['u32', batch * rowsPer], ['u32', dense.outputs], ['u32', plan(batch).splits], ['f32', alpha]]),
          (batch) =>
            active(batch, true) ? [...gridFor(Math.ceil((batch * rowsPer * dense.outputs) / 4 / LINEAR_WORKGROUP)), 1] : NO_DISPATCH,
        );
      }
    };
    const layerNorm = (label: string, buffer: GpuBufferLike, ln: GpuLayerNorm, rowsPer: number): void =>
      step(
        label,
        layerNormWgsl(precision),
        [buffer, ln.gamma, ln.beta],
        (batch) =>
          params([
            ['u32', batch * rowsPer],
            ['u32', ln.size],
            ['f32', ln.epsilon],
          ]),
        (batch) => [...gridFor(batch * rowsPer), 1],
      );

    // Input embedding
    step(
      'embed input',
      embedInputWgsl(LC0_INPUT_PLANES, w.positionChannels, precision),
      [input, g.position, embedIn],
      (batch) => params([['u32', batch * 64]]),
      (batch) => [...gridFor(Math.ceil((batch * 64 * w.inputEmbedding.inputs) / LINEAR_WORKGROUP)), 1],
    );
    matmul('input embedding', embedIn, g.inputEmbedding, x, 64, 'mish', { gate: true });

    // Encoders: x → (attention + skip, LN) → y → (FFN + skip, LN) → x
    const attentionSource = attentionWgsl(d, w.heads, precision);
    g.encoders.forEach((e, i) => {
      const p = `encoder${i}`;
      matmul(`${p} qkv`, x, e.qkv, qkv, 64, 'none');
      matmul(`${p} smolgen compress`, x, e.compress, smolCompressed, 64, 'none');
      matmul(`${p} smolgen dense1`, smolCompressed, e.smolDense1, smolHidden, 1, 'swish');
      layerNorm(`${p} smolgen ln1`, smolHidden, e.smolLn1, 1);
      matmul(`${p} smolgen dense2`, smolHidden, e.smolDense2, smolGenInput, 1, 'swish');
      layerNorm(`${p} smolgen ln2`, smolGenInput, e.smolLn2, 1);
      matmul(`${p} smolgen generate`, smolGenInput, g.generator, smolLogits, w.heads, 'none');
      step(
        `${p} attention`,
        attentionSource,
        [qkv, smolLogits, attention],
        (batch) =>
          params([
            ['u32', batch],
            ['f32', e.qkScale],
          ]),
        (batch) => [w.heads, batch, 1],
      );
      matmul(`${p} out`, attention, e.out, y, 64, 'none', { residual: x, alpha: e.attentionAlpha });
      layerNorm(`${p} ln1`, y, e.ln1, 64);
      matmul(`${p} ffn1`, y, e.ffn1, hidden, 64, 'sqrrelu');
      matmul(`${p} ffn2`, hidden, e.ffn2, x, 64, 'none', { residual: y, alpha: e.ffnAlpha });
      layerNorm(`${p} ln2`, x, e.ln2, 64);
    });

    // Policy head
    matmul('policy dense1', x, g.policyDense1, attention, 64, 'mish');
    matmul('policy qk', attention, g.policyQk, qkv, 64, 'none');
    step(
      'policy logits',
      policyWgsl(w.policy.dense1.outputs, LC0_POLICY_SIZE, precision),
      [qkv, g.promotion, g.mapping, output],
      (batch) =>
        params([
          ['u32', batch],
          ['f32', w.policy.scale],
        ]),
      (batch) => [...gridFor(Math.ceil((batch * LC0_POLICY_SIZE) / LINEAR_WORKGROUP)), 1],
    );

    // Value and moves-left heads
    matmul('value embed', x, g.valueEmbed, valueEmbed, 64, 'mish');
    matmul('value dense1', valueEmbed, g.valueDense1, valueHidden, 1, 'mish');
    matmul('mlh embed', x, g.mlhEmbed, mlhEmbed, 64, 'mish');
    matmul('mlh dense1', mlhEmbed, g.mlhDense1, mlhHidden, 1, 'mish');
    step(
      'value and mlh outputs',
      headsWgsl(w.value.dense1.outputs, w.movesLeft.dense1.outputs, LC0_POLICY_SIZE, precision),
      [valueHidden, g.valueDense2.weights, g.valueDense2.bias, mlhHidden, g.mlhDense2.weights, g.mlhDense2.bias, output],
      (batch) => params([['u32', batch]]),
      (batch) => [Math.ceil(batch / 64), 1, 1],
    );

    return { capacity, buffers, output, staging, input, residentPolicy, residentWdl, steps };
  }

  #destroyActivations(): void {
    for (const buffer of this.#activations?.buffers ?? []) buffer.destroy();
    this.#activations = undefined;
  }

  #pipeline(source: string): GpuComputePipelineLike {
    let pipeline = this.#pipelines.get(source);
    if (pipeline === undefined) {
      const module = this.#device.createShaderModule({ code: source });
      pipeline = this.#device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      this.#pipelines.set(source, pipeline);
    }
    return pipeline;
  }

  /** Uploads weights: floats in the storage type, integers (the policy mapping) as 32-bit */
  #upload(label: string, data: Float32Array | Int32Array): GpuBufferLike {
    const values = data instanceof Float32Array && this.#precision.storage === 'f16' ? toHalf(data) : data;
    // writeBuffer needs a multiple of 4 bytes, which an odd number of f16 values is not
    const bytes = new Uint8Array(Math.ceil(values.byteLength / 4) * 4);
    bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    const buffer = this.#device.createBuffer({ label, size: Math.max(16, bytes.byteLength), usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST });
    this.#device.queue.writeBuffer(buffer, 0, bytes);
    this.#weightBuffers.push(buffer);
    return buffer;
  }


  #dense(label: string, dense: Dense): GpuDense {
    return {
      inputs: dense.inputs,
      outputs: dense.outputs,
      weights: this.#upload(`${label} weights`, dense.weights),
      bias: dense.bias === undefined ? undefined : this.#upload(`${label} bias`, dense.bias),
    };
  }

  #layerNorm(label: string, ln: LayerNorm): GpuLayerNorm {
    return {
      size: ln.gamma.length,
      gamma: this.#upload(`${label} gamma`, ln.gamma),
      beta: this.#upload(`${label} beta`, ln.beta),
      epsilon: ln.epsilon,
    };
  }
}
