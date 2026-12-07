/**
 * Hand-written WebGPU lc0 attention-body network
 *
 * A forward pass is one compute pass; only inputs and outputs cross to the CPU, and runResident() keeps those on the GPU too.
 * Calls are serialized since they share the activation buffers
 */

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
import { toHalf } from './half.js';
import { BUFFER_USAGE, MAP_MODE_READ, maxStorageBytes, withErrorScopes } from '../device.js';
import attentionWgsl from './attention.wgsl?raw';
import headsWgsl from './heads.wgsl?raw';
import inputWgsl from './input.wgsl?raw';
import layerNormWgsl from './layer-norm.wgsl?raw';
import matmulWgsl from './matmul.wgsl?raw';

/** 'f16': f16 weights and activations, with each matmul K tile summed in f16 and added into f32 */
export type Precision = 'f32' | 'f16';
export const F32: Precision = 'f32';
export const F16_MIXED: Precision = 'f16';

export interface MatmulTiling {
  readonly tileM: number;
  readonly tileN: number;
  readonly tileK: number;
}

export interface WebGpuLc0NetworkOptions {
  /** Default 64; larger batches grow the buffers */
  readonly initialCapacity?: number;
  readonly tiling?: MatmulTiling;
  /** Default F32; f16 needs a device with 'shader-f16' */
  readonly precision?: Precision;
}

export interface StepTiming {
  readonly label: string;
  readonly ms: number;
}

/** Output buffer layout: all policies, then all WDLs, then all moves-left */
const OUTPUTS_PER_POSITION = LC0_POLICY_SIZE + 3 + 1;
const PARAMS_BYTES = 32;
const NO_DISPATCH: readonly [number, number, number] = [0, 0, 0];
const LINEAR_WORKGROUP = 256;

const DEFAULT_TILING: MatmulTiling = { tileM: 64, tileN: 64, tileK: 16 };
const SKINNY_TILING: MatmulTiling = { tileM: 8, tileN: 128, tileK: 16 };
const SKINNY_MAX_ROWS = 32;

// matmul.wgsl's ACTIVATION and EPILOGUE values
const ACTIVATIONS: Record<Activation, number> = { none: 0, mish: 1, swish: 2, sqrrelu: 3, relu: 4 };
const EPILOGUES = { none: 0, residual: 1, gate: 2 } as const;

const PARTIALS_FLOATS = 1 << 21;
/** Matmuls with fewer threads than this are split along K (about four workgroups per core on an 8-core M2) */
const SPLIT_TARGET_THREADS = 32 * 256;
const MIN_SPLIT_K = 128;

/** Splits along K only when the output tiles alone cannot fill the GPU */
export function splitPlan(m: number, n: number, k: number, tiling: MatmulTiling): { readonly splits: number; readonly chunk: number } {
  const threads = Math.ceil(m / tiling.tileM) * Math.ceil(n / tiling.tileN) * (tiling.tileM / 4) * (tiling.tileN / 4);
  const wanted = Math.min(Math.ceil(SPLIT_TARGET_THREADS / threads), Math.floor(k / MIN_SPLIT_K), Math.floor(PARTIALS_FLOATS / (m * n)));
  if (wanted <= 1) return { splits: 1, chunk: k };
  const chunk = Math.ceil(k / wanted / tiling.tileK) * tiling.tileK;
  return { splits: Math.ceil(k / chunk), chunk };
}

/** Splits n workgroups into a 2D grid when it exceeds the 65535 per-dimension limit */
function gridFor(n: number): readonly [number, number] {
  const max = 65535;
  return n <= max ? [Math.max(n, 1), 1] : [max, Math.ceil(n / max)];
}

function storageBytes(precision: Precision): number {
  return precision === 'f16' ? 2 : 4;
}

interface GpuDense {
  readonly inputs: number;
  readonly outputs: number;
  readonly weights: GPUBuffer;
  readonly bias: GPUBuffer | undefined;
}

interface GpuLayerNorm {
  readonly size: number;
  readonly gamma: GPUBuffer;
  readonly beta: GPUBuffer;
  readonly epsilon: number;
}

interface GpuFfn {
  readonly dense1: GpuDense;
  readonly activation: Activation;
  readonly dense2: GpuDense;
  readonly alpha: number;
  readonly ln: GpuLayerNorm;
}

interface Step {
  readonly label: string;
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly params: GPUBuffer;
  readonly paramsFor: (batch: number) => ArrayBuffer;
  /** x = 0 skips the dispatch for that batch size */
  readonly gridFor: (batch: number) => readonly [number, number, number];
}

interface Activations {
  readonly capacity: number;
  readonly buffers: readonly GPUBuffer[];
  readonly output: GPUBuffer;
  readonly staging: GPUBuffer;
  readonly input: GPUBuffer;
  readonly residentPolicy: GPUBuffer;
  readonly residentWdl: GPUBuffer;
  readonly steps: readonly Step[];
}

/** The caller keeps ownership of the device; dispose() frees only this network's buffers */
export async function createWebGpuLc0Network(
  device: GPUDevice,
  weights: AttentionNetworkWeights,
  options: WebGpuLc0NetworkOptions = {},
): Promise<WebGpuLc0Network> {
  checkPrecision(device, options.precision ?? F32);
  const network = await withErrorScopes(device, 'lc0 network creation', () => new WebGpuLc0Network(device, weights, options.tiling, options.precision));
  await network.reserve(options.initialCapacity ?? 64);
  return network;
}

function checkPrecision(device: GPUDevice, precision: Precision): void {
  if (precision === 'f16' && !device.features.has('shader-f16')) {
    throw new Error("f16 precision needs a device created with the 'shader-f16' feature");
  }
}

function checkTiling(tiling: MatmulTiling): void {
  const { tileM, tileN, tileK } = tiling;
  if (![tileM, tileN, tileK].every((x) => x % 4 === 0) || ((tileK * tileN) / 4) % ((tileM / 4) * (tileN / 4)) !== 0) {
    throw new Error(`Unsupported matmul tiling ${JSON.stringify(tiling)}`);
  }
}

export class WebGpuLc0Network implements Lc0Network {
  readonly #device: GPUDevice;
  readonly #weights: AttentionNetworkWeights;
  readonly #weightBuffers: GPUBuffer[] = [];
  readonly #modules = new Map<string, GPUShaderModule>();
  readonly #pipelines = new Map<string, GPUComputePipeline>();
  /** Bound for a missing bias and unused kernel inputs */
  readonly #zeros: GPUBuffer;
  #widestDense = 0;
  readonly #gpu: {
    readonly position: { readonly kind: 'table'; readonly table: GPUBuffer } | { readonly kind: 'dense'; readonly dense: GpuDense };
    readonly inputEmbedding: GpuDense;
    readonly inputLn: GpuLayerNorm | undefined;
    readonly gateMul: GPUBuffer;
    readonly gateAdd: GPUBuffer;
    readonly inputFfn: GpuFfn | undefined;
    readonly generator: GpuDense;
    readonly encoders: readonly {
      readonly qkv: GpuDense;
      readonly qkScale: number;
      readonly compress: GpuDense;
      readonly smolActivation: Activation;
      readonly smolDense1: GpuDense;
      readonly smolLn1: GpuLayerNorm;
      readonly smolDense2: GpuDense;
      readonly smolLn2: GpuLayerNorm;
      readonly out: GpuDense;
      readonly attentionAlpha: number;
      readonly ln1: GpuLayerNorm;
      readonly ffn: GpuFfn;
    }[];
    readonly policyDense1: GpuDense;
    readonly policyQk: GpuDense;
    readonly promotion: GPUBuffer;
    readonly mapping: GPUBuffer;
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

  constructor(device: GPUDevice, weights: AttentionNetworkWeights, tiling: MatmulTiling = DEFAULT_TILING, precision: Precision = F32) {
    this.#device = device;
    this.#tiling = tiling;
    this.#precision = precision;
    checkPrecision(device, precision);
    checkTiling(tiling);
    this.#weights = weights;
    const w = weights;
    this.#gpu = {
      position:
        w.position.kind === 'table'
          ? { kind: 'table', table: this.#upload('position encoding', w.position.table) }
          : { kind: 'dense', dense: this.#dense('position encoding', w.position.dense) },
      inputEmbedding: this.#dense('input embedding', w.inputEmbedding),
      inputLn: w.inputLn === undefined ? undefined : this.#layerNorm('input embedding ln', w.inputLn),
      gateMul: this.#upload('gate mul', w.gateMul),
      gateAdd: this.#upload('gate add', w.gateAdd),
      inputFfn: w.inputFfn === undefined ? undefined : this.#ffn('input embedding', w.inputFfn),
      generator: this.#dense('smolgen generator', w.smolgenGenerator),
      encoders: w.encoders.map((e, i) => ({
        qkv: this.#dense(`encoder${i} qkv`, e.qkv),
        qkScale: e.qkScale,
        compress: this.#dense(`encoder${i} smolgen compress`, e.smolgen.compress),
        smolActivation: e.smolgen.activation,
        smolDense1: this.#dense(`encoder${i} smolgen dense1`, e.smolgen.dense1),
        smolLn1: this.#layerNorm(`encoder${i} smolgen ln1`, e.smolgen.ln1),
        smolDense2: this.#dense(`encoder${i} smolgen dense2`, e.smolgen.dense2),
        smolLn2: this.#layerNorm(`encoder${i} smolgen ln2`, e.smolgen.ln2),
        out: this.#dense(`encoder${i} out`, e.out),
        attentionAlpha: e.attentionAlpha,
        ln1: this.#layerNorm(`encoder${i} ln1`, e.ln1),
        ffn: this.#ffn(`encoder${i}`, e.ffn),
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
    this.#zeros = device.createBuffer({ label: 'zeros', size: Math.max(16, this.#widestDense * 4), usage: BUFFER_USAGE.STORAGE });
    this.#weightBuffers.push(this.#zeros);
  }

  get capacity(): number {
    return this.#activations?.capacity ?? 0;
  }

  async reserve(positions: number): Promise<void> {
    if (this.#activations !== undefined && this.#activations.capacity >= positions) return;
    const capacity = Math.max(positions, 2 * (this.#activations?.capacity ?? 0));
    const limit = this.#maxCapacity();
    if (positions > limit) {
      throw new Error(`A batch of ${positions} positions exceeds this device's buffer limits (at most ${limit})`);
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
   * Forward pass on planes already on this device, without reading back
   * The returned buffers are valid until the next run; planes needs COPY_SRC usage
   */
  runResident(planes: GPUBuffer, batch: number): Promise<{ readonly policy: GPUBuffer; readonly wdl: GPUBuffer }> {
    const result = this.#queue.then(() => this.#runResident(planes, batch));
    this.#queue = result.catch(() => undefined);
    return result;
  }

  /** Times each dispatch in its own pass; the sum runs a bit over run(). Needs 'timestamp-query' */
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
    if (this.#disposed) throw new Error('The network has been disposed');
    if (!Number.isInteger(batch) || batch < 1 || planes.length !== batch * LC0_INPUT_SIZE) {
      throw new Error(`Expected ${batch} × ${LC0_INPUT_SIZE} input values, got ${planes.length}`);
    }
    await this.reserve(batch);
    const act = this.#activations!;
    const bytes = batch * OUTPUTS_PER_POSITION * 4;

    await this.#submit(batch, (encoder) => encoder.copyBufferToBuffer(act.output, 0, act.staging, 0, bytes), () => {
      this.#device.queue.writeBuffer(act.input, 0, planes);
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
    await this.#submit(batch, (encoder) => {
      encoder.copyBufferToBuffer(act.output, 0, act.residentPolicy, 0, policyBytes);
      encoder.copyBufferToBuffer(act.output, policyBytes, act.residentWdl, 0, batch * 3 * 4);
    }, (encoder) => encoder.copyBufferToBuffer(planes, 0, act.input, 0, inputBytes));
    return { policy: act.residentPolicy, wdl: act.residentWdl };
  }

  async #submit(
    batch: number,
    after: (encoder: GPUCommandEncoder) => void,
    load: (encoder: GPUCommandEncoder) => void,
  ): Promise<void> {
    const act = this.#activations!;
    const device = this.#device;
    await withErrorScopes(device, 'lc0 network run', () => {
      if (this.#paramsBatch !== batch) {
        for (const step of act.steps) device.queue.writeBuffer(step.params, 0, step.paramsFor(batch));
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
    if (!device.features.has('timestamp-query')) {
      throw new Error("profile() needs a device created with the 'timestamp-query' feature");
    }
    await this.#run(planes, batch);
    const steps = this.#activations!.steps;
    const count = 2 * steps.length;
    const querySet = device.createQuerySet({ type: 'timestamp', count });
    const resolved = device.createBuffer({ size: count * 8, usage: BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC });
    const staging = device.createBuffer({ size: count * 8, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
    try {
      await withErrorScopes(device, 'lc0 network profile', () => {
        const encoder = device.createCommandEncoder();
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

  #maxCapacity(): number {
    const w = this.#weights;
    const bytes = storageBytes(this.#precision);
    const perPosition = Math.max(
      w.heads * 64 * 64 * bytes, // smolgen attention logits
      64 * Math.max(this.#maxFfn(), w.inputEmbedding.inputs, 3 * w.embedding) * bytes,
      LC0_INPUT_SIZE * 4,
    );
    return Math.floor(maxStorageBytes(this.#device.limits) / perPosition);
  }

  #maxFfn(): number {
    const w = this.#weights;
    return Math.max(...w.encoders.map((e) => e.ffn.dense1.outputs), w.inputFfn?.dense1.outputs ?? 0);
  }

  #allocate(capacity: number): Activations {
    const w = this.#weights;
    const g = this.#gpu;
    const d = w.embedding;
    const rows = capacity * 64;
    const buffers: GPUBuffer[] = [];
    const precision = this.#precision;
    const elementBytes = storageBytes(precision);
    const storage = (label: string, values: number, f32 = false): GPUBuffer => {
      const buffer = this.#device.createBuffer({
        label,
        size: Math.max(16, Math.ceil((values * (f32 ? 4 : elementBytes)) / 16) * 16),
        usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST,
      });
      buffers.push(buffer);
      return buffer;
    };
    const e0 = w.encoders[0]!.smolgen;
    const maxFfn = this.#maxFfn();

    const input = storage('input planes', capacity * LC0_INPUT_SIZE, true);
    const embedIn = storage('embedding input', rows * w.inputEmbedding.inputs);
    const learned = g.position.kind === 'dense';
    const positionIn = learned ? storage('position encoding input', capacity * 64 * LC0_DENSE_POSITION_PLANES) : undefined;
    const positionOut = learned ? storage('position encoding', rows * w.positionChannels) : undefined;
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
    const zeros = this.#zeros;
    const types = precision === 'f16' ? 'enable f16;\nalias S = f16;\n' : 'alias S = f32;\n';
    const matmulCode = types + matmulWgsl;
    const mixed = precision === 'f16' ? 1 : 0;

    const steps: Step[] = [];
    const params = (values: readonly (readonly ['u32' | 'f32', number])[]): ArrayBuffer => {
      const data = new ArrayBuffer(PARAMS_BYTES);
      const view = new DataView(data);
      values.forEach(([type, value], i) => (type === 'u32' ? view.setUint32(4 * i, value, true) : view.setFloat32(4 * i, value, true)));
      return data;
    };
    const step = (
      label: string,
      pipeline: GPUComputePipeline,
      bindings: readonly (GPUBuffer | undefined)[],
      paramsFor: Step['paramsFor'],
      grid: Step['gridFor'],
    ): void => {
      const uniform = this.#device.createBuffer({ label: `${label} params`, size: PARAMS_BYTES, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST });
      buffers.push(uniform);
      const entries = [{ binding: 0, resource: { buffer: uniform } }];
      bindings.forEach((buffer, i) => {
        if (buffer !== undefined) entries.push({ binding: i + 1, resource: { buffer } });
      });
      const bindGroup = this.#device.createBindGroup({ label, layout: pipeline.getBindGroupLayout(0), entries });
      steps.push({ label, pipeline, bindGroup, params: uniform, paramsFor, gridFor: grid });
    };

    /** rowsPer: rows of A per position (64 per-square, 1 per-position, heads for the smolgen generator) */
    const matmul = (
      label: string,
      a: GPUBuffer,
      dense: GpuDense,
      c: GPUBuffer,
      rowsPer: number,
      activation: Activation,
      epilogue: { readonly residual: GPUBuffer; readonly alpha: number } | { readonly gate: true } | undefined = undefined,
    ): void => {
      if (dense.inputs % 4 !== 0 || dense.outputs % 4 !== 0) {
        throw new Error(`${label}: the matmul kernel needs inputs and outputs divisible by 4, got ${dense.inputs} × ${dense.outputs}`);
      }
      const gate = epilogue !== undefined && 'gate' in epilogue;
      const residual = epilogue !== undefined && 'residual' in epilogue ? epilogue.residual : undefined;
      const finish = { ACTIVATION: ACTIVATIONS[activation], EPILOGUE: EPILOGUES[gate ? 'gate' : residual === undefined ? 'none' : 'residual'] };
      const alpha = epilogue !== undefined && 'alpha' in epilogue ? epilogue.alpha : 1;
      // Bindings 3 to 8: bias, C, R, G, H and the split-K partials
      const outputs = [dense.bias ?? zeros, c, residual ?? zeros, gate ? g.gateMul : zeros, gate ? g.gateAdd : zeros, partials];
      const reduce = this.#pipeline(matmulCode, 'matmul_reduce', finish);
      // Per-position layers can have very few rows, so they also get a skinny tiling
      const tilings = rowsPer < 64 ? [tiling, SKINNY_TILING] : [tiling];
      const choose = (batch: number): MatmulTiling => (tilings.length > 1 && batch * rowsPer <= SKINNY_MAX_ROWS ? SKINNY_TILING : tiling);
      for (const t of tilings) {
        const tile = { MIXED: mixed, TILE_M: t.tileM, TILE_N: t.tileN, TILE_K: t.tileK };
        const suffix = t === tiling ? '' : ' (skinny)';
        const plan = (batch: number) => splitPlan(batch * rowsPer, dense.outputs, dense.inputs, t);
        const active = (batch: number, split: boolean): boolean => choose(batch) === t && plan(batch).splits > 1 === split;
        const tiles = (batch: number): readonly [number, number] => [Math.ceil(dense.outputs / t.tileN), Math.ceil((batch * rowsPer) / t.tileM)];
        const paramsFor = (batch: number): ArrayBuffer =>
          params([['u32', batch * rowsPer], ['u32', dense.outputs], ['u32', dense.inputs], ['u32', plan(batch).chunk], ['f32', alpha]]);
        // For each batch size exactly one runs: the fused matmul or the split pair
        step(
          `${label}${suffix}`,
          this.#pipeline(matmulCode, 'matmul', { ...finish, ...tile }),
          [a, dense.weights, ...outputs],
          paramsFor,
          (batch) => (active(batch, false) ? [...tiles(batch), 1] : NO_DISPATCH),
        );
        step(
          `${label}${suffix} split-k`,
          this.#pipeline(matmulCode, 'matmul', { ...tile, SPLIT: 1 }),
          [a, dense.weights, ...outputs],
          paramsFor,
          (batch) => (active(batch, true) ? [...tiles(batch), plan(batch).splits] : NO_DISPATCH),
        );
        step(
          `${label}${suffix} split-k reduce`,
          reduce,
          [undefined, undefined, ...outputs],
          paramsFor,
          (batch) =>
            active(batch, true) ? [...gridFor(Math.ceil((batch * rowsPer * dense.outputs) / 4 / LINEAR_WORKGROUP)), 1] : NO_DISPATCH,
        );
      }
    };
    const layerNorm = (label: string, buffer: GPUBuffer, ln: GpuLayerNorm, rowsPer: number, gate = false): void =>
      step(
        label,
        this.#pipeline(types + layerNormWgsl, 'layer_norm', { GATE: gate ? 1 : 0 }),
        [buffer, ln.gamma, ln.beta, gate ? g.gateMul : zeros, gate ? g.gateAdd : zeros],
        (batch) =>
          params([
            ['u32', batch * rowsPer],
            ['u32', ln.size],
            ['f32', ln.epsilon],
          ]),
        (batch) => [...gridFor(batch * rowsPer), 1],
      );

    // ffn.dense1: a → hidden; ffn.dense2: hidden → b with skip a; LN on b
    const ffn = (label: string, a: GPUBuffer, b: GPUBuffer, f: GpuFfn): void => {
      matmul(`${label} ffn1`, a, f.dense1, hidden, 64, f.activation);
      matmul(`${label} ffn2`, hidden, f.dense2, b, 64, 'none', { residual: a, alpha: f.alpha });
      layerNorm(`${label} ln2`, b, f.ln, 64);
    };

    const inputCode = types + inputWgsl;
    if (g.position.kind === 'dense') {
      step(
        'position encoding input',
        this.#pipeline(inputCode, 'plane_slice', { PLANES: LC0_INPUT_PLANES, SLICE: LC0_DENSE_POSITION_PLANES }),
        [input, undefined, positionIn],
        (batch) => params([['u32', batch]]),
        (batch) => [...gridFor(Math.ceil((batch * 64 * LC0_DENSE_POSITION_PLANES) / LINEAR_WORKGROUP)), 1],
      );
      matmul('position encoding', positionIn!, g.position.dense, positionOut!, 1, 'none');
    }
    step(
      'embed input',
      this.#pipeline(inputCode, 'embed_input', { PLANES: LC0_INPUT_PLANES, POSITION_CHANNELS: w.positionChannels, PER_POSITION: learned ? 1 : 0 }),
      [input, g.position.kind === 'table' ? g.position.table : positionOut, embedIn],
      (batch) => params([['u32', batch]]),
      (batch) => [...gridFor(Math.ceil((batch * 64 * w.inputEmbedding.inputs) / LINEAR_WORKGROUP)), 1],
    );
    if (g.inputLn === undefined) {
      matmul('input embedding', embedIn, g.inputEmbedding, x, 64, 'mish', { gate: true });
    } else {
      // PE_DENSE: LayerNorm before the gates, then an FFN that ends in x
      matmul('input embedding', embedIn, g.inputEmbedding, y, 64, 'mish');
      layerNorm('input embedding ln', y, g.inputLn, 64, true);
      ffn('input embedding', y, x, g.inputFfn!);
    }

    // Encoders: x → (attention + skip, LN) → y → (FFN + skip, LN) → x
    const depth = d / w.heads;
    if (depth % 4 !== 0 || d % 4 !== 0) throw new Error(`Unsupported attention shape: ${d} channels in ${w.heads} heads`);
    const attend = this.#pipeline(`${types}const D4 = ${depth / 4}u;\n${attentionWgsl}`, 'attention', { HEADS: w.heads });
    g.encoders.forEach((e, i) => {
      const p = `encoder${i}`;
      matmul(`${p} qkv`, x, e.qkv, qkv, 64, 'none');
      matmul(`${p} smolgen compress`, x, e.compress, smolCompressed, 64, 'none');
      matmul(`${p} smolgen dense1`, smolCompressed, e.smolDense1, smolHidden, 1, e.smolActivation);
      layerNorm(`${p} smolgen ln1`, smolHidden, e.smolLn1, 1);
      matmul(`${p} smolgen dense2`, smolHidden, e.smolDense2, smolGenInput, 1, e.smolActivation);
      layerNorm(`${p} smolgen ln2`, smolGenInput, e.smolLn2, 1);
      matmul(`${p} smolgen generate`, smolGenInput, g.generator, smolLogits, w.heads, 'none');
      step(`${p} attention`, attend, [qkv, smolLogits, attention], () => params([['f32', e.qkScale]]), (batch) => [w.heads, batch, 1]);
      matmul(`${p} out`, attention, e.out, y, 64, 'none', { residual: x, alpha: e.attentionAlpha });
      layerNorm(`${p} ln1`, y, e.ln1, 64);
      ffn(p, y, x, e.ffn);
    });

    // Policy head
    matmul('policy dense1', x, g.policyDense1, attention, 64, 'mish');
    matmul('policy qk', attention, g.policyQk, qkv, 64, 'none');
    const headsCode = types + headsWgsl;
    step(
      'policy logits',
      this.#pipeline(headsCode, 'policy_logits', { POLICY_SIZE: LC0_POLICY_SIZE, DEPTH: w.policy.dense1.outputs }),
      [output, qkv, g.promotion, g.mapping],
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
      this.#pipeline(headsCode, 'value_outputs', {
        POLICY_SIZE: LC0_POLICY_SIZE,
        VALUE_HIDDEN: w.value.dense1.outputs,
        MOVES_LEFT_HIDDEN: w.movesLeft.dense1.outputs,
      }),
      [
        output,
        undefined,
        undefined,
        undefined,
        valueHidden,
        g.valueDense2.weights,
        g.valueDense2.bias ?? zeros,
        mlhHidden,
        g.mlhDense2.weights,
        g.mlhDense2.bias ?? zeros,
      ],
      (batch) => params([['u32', batch]]),
      (batch) => [Math.ceil(batch / 64), 1, 1],
    );

    return { capacity, buffers, output, staging, input, residentPolicy, residentWdl, steps };
  }

  #destroyActivations(): void {
    for (const buffer of this.#activations?.buffers ?? []) buffer.destroy();
    this.#activations = undefined;
  }

  // Cached by code, entry point and override constants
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

  #upload(label: string, data: Float32Array | Int32Array): GPUBuffer {
    const values = data instanceof Float32Array && this.#precision === 'f16' ? toHalf(data) : data;
    // writeBuffer needs a multiple of 4 bytes
    const bytes = new Uint8Array(Math.ceil(values.byteLength / 4) * 4);
    bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    const buffer = this.#device.createBuffer({ label, size: Math.max(16, bytes.byteLength), usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST });
    this.#device.queue.writeBuffer(buffer, 0, bytes);
    this.#weightBuffers.push(buffer);
    return buffer;
  }

  #dense(label: string, dense: Dense): GpuDense {
    this.#widestDense = Math.max(this.#widestDense, dense.outputs);
    return {
      inputs: dense.inputs,
      outputs: dense.outputs,
      weights: this.#upload(`${label} weights`, dense.weights),
      bias: dense.bias === undefined ? undefined : this.#upload(`${label} bias`, dense.bias),
    };
  }

  #ffn(label: string, ffn: FfnWeights): GpuFfn {
    return {
      dense1: this.#dense(`${label} ffn1`, ffn.dense1),
      activation: ffn.activation,
      dense2: this.#dense(`${label} ffn2`, ffn.dense2),
      alpha: ffn.alpha,
      ln: this.#layerNorm(`${label} ln2`, ffn.ln),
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
