/**
 * GpuParticleSelector: Phase B particle selection on WebGPU (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §7)
 *
 * Holds a GPU mirror of the flat particle tree (node headers, child slots, thresholds), preallocated at the search's capacity
 * (Alg. 2 step 1). Each select() uploads the nodes the search marked dirty, dispatches one invocation per particle and reads back
 * every particle's path. The output has exactly the shape and contents of the CPU selector's (src/pmcts/select-cpu.ts)
 */

import { PmctsError } from '../pmcts/errors.js';
import type { ParticleCapacity } from '../pmcts/particle.js';
import type { ParticleSelector, SelectionRequest, SelectionResult } from '../pmcts/select-cpu.js';
import { assertCounterRange } from '../pmcts/thresholds.js';
import { NODE_WORDS, type FlatTree } from '../pmcts/tree.js';
import {
  BUFFER_USAGE,
  MAP_MODE_READ,
  maxStorageBytes,
  withErrorScopes,
  type GpuBufferLike,
  type GpuComputePipelineLike,
  type GpuDeviceLike,
} from './device.js';
import {
  PARTICLE_BINDINGS,
  PARTICLE_END_BYTES,
  PARTICLE_PARAMS_BYTES,
  PARTICLE_STATUS,
  PARTICLE_WGSL,
  PARTICLE_WORKGROUP_SIZE,
} from './particle-select.wgsl.js';

export type GpuParticleErrorCode =
  | 'invalid-options'
  | 'device-limits'
  | 'webgpu-error'
  | 'device-lost'
  | 'readback-failed'
  | 'kernel-status'
  | 'disposed';

export class GpuParticleError extends Error {
  readonly code: GpuParticleErrorCode;

  constructor(code: GpuParticleErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'GpuParticleError';
    this.code = code;
  }
}

/** The kernel's resource needs: 5 storage buffers and 1 uniform buffer in group 0 */
const REQUIRED_STORAGE_BUFFERS = 5;

interface Buffers {
  readonly nodes: GpuBufferLike;
  readonly child: GpuBufferLike;
  readonly thresh: GpuBufferLike;
  readonly paths: GpuBufferLike;
  readonly ends: GpuBufferLike;
  readonly params: GpuBufferLike;
}

export interface GpuParticleSelectorOptions {
  /** Test-only replacement kernel source (mutants, PB-M1/M2) */
  readonly wgsl?: string;
}

export class GpuParticleSelector implements ParticleSelector {
  readonly name = 'gpu';
  readonly device: GpuDeviceLike;
  readonly capacity: ParticleCapacity;
  readonly #pipeline: GpuComputePipelineLike;
  readonly #buffers: Buffers;
  readonly #bindGroup: unknown;
  #uploadedNodes = 0;
  #lost: string | null = null;
  #disposed = false;
  #pending = false;

  private constructor(device: GpuDeviceLike, capacity: ParticleCapacity, pipeline: GpuComputePipelineLike, buffers: Buffers, bindGroup: unknown) {
    this.device = device;
    this.capacity = capacity;
    this.#pipeline = pipeline;
    this.#buffers = buffers;
    this.#bindGroup = bindGroup;
    void device.lost.then((info) => {
      this.#lost = `${info.reason}: ${info.message}`;
    });
  }

  /**
   * Compiles the kernel and allocates the mirror and output buffers for a search of the given capacity
   *
   * @throws GpuParticleError 'invalid-options', 'device-limits' or 'webgpu-error'
   */
  static async create(device: GpuDeviceLike, capacity: ParticleCapacity, options: GpuParticleSelectorOptions = {}): Promise<GpuParticleSelector> {
    for (const key of ['nodes', 'edges', 'particles', 'maxDepth'] as const) {
      if (!Number.isSafeInteger(capacity[key]) || capacity[key] < 1) throw new GpuParticleError('invalid-options', `capacity.${key} must be a positive integer`);
    }
    const limits = device.limits;
    if (limits.maxStorageBuffersPerShaderStage < REQUIRED_STORAGE_BUFFERS || limits.maxUniformBuffersPerShaderStage < 1) {
      throw new GpuParticleError('device-limits', 'The device cannot bind the particle kernel buffers');
    }
    const workgroups = Math.ceil(capacity.particles / PARTICLE_WORKGROUP_SIZE);
    if (workgroups > limits.maxComputeWorkgroupsPerDimension || limits.maxComputeInvocationsPerWorkgroup < PARTICLE_WORKGROUP_SIZE) {
      throw new GpuParticleError('device-limits', `${capacity.particles} particles need ${workgroups} workgroups of ${PARTICLE_WORKGROUP_SIZE}`);
    }
    const sizes = {
      nodes: capacity.nodes * NODE_WORDS * 4,
      child: capacity.edges * 4,
      thresh: capacity.edges * 4,
      paths: capacity.particles * capacity.maxDepth * 4,
      ends: capacity.particles * PARTICLE_END_BYTES,
    };
    const limit = maxStorageBytes(limits);
    for (const [name, bytes] of Object.entries(sizes)) {
      if (bytes > limit) throw new GpuParticleError('device-limits', `The ${name} buffer needs ${bytes} bytes, above the binding limit ${limit}`);
    }

    const code = options.wgsl ?? PARTICLE_WGSL;
    const module = device.createShaderModule({ code, label: 'pcz-particle-select' });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) {
      throw new GpuParticleError('webgpu-error', `Particle kernel compilation failed: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
    }
    const storage = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC;
    try {
      return await withErrorScopes(device, 'particle selector setup', () => {
        const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: 'pcz-particle-select' });
        const buffers: Buffers = {
          nodes: device.createBuffer({ size: sizes.nodes, usage: storage | BUFFER_USAGE.COPY_DST, label: 'pcz-particle-nodes' }),
          child: device.createBuffer({ size: sizes.child, usage: storage | BUFFER_USAGE.COPY_DST, label: 'pcz-particle-child' }),
          thresh: device.createBuffer({ size: sizes.thresh, usage: storage | BUFFER_USAGE.COPY_DST, label: 'pcz-particle-thresh' }),
          paths: device.createBuffer({ size: sizes.paths, usage: storage, label: 'pcz-particle-paths' }),
          ends: device.createBuffer({ size: sizes.ends, usage: storage, label: 'pcz-particle-ends' }),
          params: device.createBuffer({ size: PARTICLE_PARAMS_BYTES, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, label: 'pcz-particle-params' }),
        };
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: (Object.keys(PARTICLE_BINDINGS) as (keyof Buffers)[]).map((name) => ({ binding: PARTICLE_BINDINGS[name], resource: { buffer: buffers[name] } })),
          label: 'pcz-particle-bindings',
        });
        return new GpuParticleSelector(device, capacity, pipeline, buffers, bindGroup);
      });
    } catch (error) {
      if (error instanceof GpuParticleError) throw error;
      throw new GpuParticleError('webgpu-error', (error as Error).message, { cause: error });
    }
  }

  /**
   * Uploads the dirty nodes, runs one dispatch of ceil(N/64) workgroups and returns every particle's path
   *
   * @throws PmctsError 'depth-overflow' or 'rng-range', exactly where the CPU selector throws them
   * @throws GpuParticleError for any other kernel status or WebGPU failure
   */
  async select(request: SelectionRequest): Promise<SelectionResult> {
    this.#assertUsable();
    if (this.#pending) throw new GpuParticleError('invalid-options', 'A selection is already pending on this selector');
    const { tree, iteration, particles, maxDepth, key } = request;
    if (particles !== this.capacity.particles || maxDepth !== this.capacity.maxDepth) {
      throw new GpuParticleError('invalid-options', `The selector was built for N = ${this.capacity.particles}, D = ${this.capacity.maxDepth}`);
    }
    if (tree.nodeCapacity > this.capacity.nodes || tree.edgeCapacity > this.capacity.edges) {
      throw new GpuParticleError('invalid-options', 'The tree is larger than the selector capacity');
    }
    assertCounterRange(iteration, particles, maxDepth);
    this.#pending = true;
    try {
      return await this.#select(request);
    } finally {
      this.#pending = false;
    }
  }

  async #select(request: SelectionRequest): Promise<SelectionResult> {
    const { tree, iteration, particles, maxDepth, key } = request;
    const device = this.device;
    const pathBytes = particles * maxDepth * 4;
    const endBytes = particles * PARTICLE_END_BYTES;
    const staging = await this.#scoped('particle dispatch', () => {
      this.#upload(tree, request.dirty);
      const params = new Uint32Array([tree.nodeCount, tree.edgeCount, particles, maxDepth, key >>> 0, iteration * particles * maxDepth, 0, 0]);
      device.queue.writeBuffer(this.#buffers.params, 0, new Uint8Array(params.buffer));
      const read = {
        paths: device.createBuffer({ size: pathBytes, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, label: 'pcz-particle-paths-staging' }),
        ends: device.createBuffer({ size: endBytes, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, label: 'pcz-particle-ends-staging' }),
      };
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.#pipeline);
      pass.setBindGroup(0, this.#bindGroup);
      pass.dispatchWorkgroups(Math.ceil(particles / PARTICLE_WORKGROUP_SIZE), 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(this.#buffers.paths, 0, read.paths, 0, pathBytes);
      encoder.copyBufferToBuffer(this.#buffers.ends, 0, read.ends, 0, endBytes);
      device.queue.submit([encoder.finish()]);
      return read;
    });
    let rawPaths: Uint32Array;
    let rawEnds: Uint32Array;
    try {
      rawPaths = new Uint32Array(await this.#read(staging.paths, pathBytes));
      rawEnds = new Uint32Array(await this.#read(staging.ends, endBytes));
    } finally {
      staging.paths.destroy();
      staging.ends.destroy();
    }

    const paths = new Uint32Array(particles * maxDepth);
    const lengths = new Uint32Array(particles);
    const ends = new Uint32Array(particles);
    for (let n = 0; n < particles; n++) {
      const length = rawEnds[4 * n]!;
      const kind = rawEnds[4 * n + 1]!;
      const status = rawEnds[4 * n + 2]!;
      const at = rawEnds[4 * n + 3]!;
      if (status === PARTICLE_STATUS.DEPTH_OVERFLOW) throw new PmctsError('depth-overflow', `Particle ${n} needs more than D = ${maxDepth} steps (GPU)`);
      if (status !== PARTICLE_STATUS.OK) throw new GpuParticleError('kernel-status', `Particle ${n} stopped with status ${status} at node ${at}`);
      if (length < 1 || length > maxDepth) throw new GpuParticleError('kernel-status', `Particle ${n} reported length ${length}`);
      paths.set(rawPaths.subarray(n * maxDepth, n * maxDepth + length), n * maxDepth);
      lengths[n] = length;
      ends[n] = kind;
    }
    return { paths, lengths, ends };
  }

  /** Writes the headers, child slots and thresholds of the dirty nodes; everything on the first call. Runs of consecutive nodes coalesce */
  #upload(tree: FlatTree, dirty: readonly number[]): void {
    const queue = this.device.queue;
    const nodes = this.#uploadedNodes === 0 ? Array.from({ length: tree.nodeCount }, (_, k) => k) : [...dirty];
    for (const n of nodes) {
      if (!Number.isSafeInteger(n) || n < 0 || n >= tree.nodeCount) throw new GpuParticleError('invalid-options', `Dirty node ${n} is outside the tree`);
    }
    let k = 0;
    while (k < nodes.length) {
      let end = k;
      while (end + 1 < nodes.length && nodes[end + 1] === nodes[end]! + 1) end++;
      const first = nodes[k]!;
      const last = nodes[end]!;
      queue.writeBuffer(this.#buffers.nodes, first * NODE_WORDS * 4, bytes(tree.nodes, first * NODE_WORDS, (last + 1) * NODE_WORDS));
      const edgeStart = tree.nodes[first * NODE_WORDS]!;
      const edgeEnd = tree.nodes[last * NODE_WORDS]! + tree.nodes[last * NODE_WORDS + 1]!;
      if (edgeEnd > edgeStart) {
        queue.writeBuffer(this.#buffers.child, edgeStart * 4, bytes(tree.child, edgeStart, edgeEnd));
        queue.writeBuffer(this.#buffers.thresh, edgeStart * 4, bytes(tree.thresh, edgeStart, edgeEnd));
      }
      k = end + 1;
    }
    this.#uploadedNodes = Math.max(this.#uploadedNodes, tree.nodeCount);
  }

  /** Reads the mirror back (PB-G4): node headers for nodeCount nodes, and child and thresholds for edgeCount slots */
  async readMirror(nodeCount: number, edgeCount: number): Promise<{ nodes: Uint32Array; child: Uint32Array; thresh: Uint32Array }> {
    this.#assertUsable();
    const device = this.device;
    const sizes = { nodes: Math.max(4, nodeCount * NODE_WORDS * 4), child: Math.max(4, edgeCount * 4), thresh: Math.max(4, edgeCount * 4) };
    const staging = await this.#scoped('particle mirror readback', () => {
      const out = {
        nodes: device.createBuffer({ size: sizes.nodes, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST }),
        child: device.createBuffer({ size: sizes.child, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST }),
        thresh: device.createBuffer({ size: sizes.thresh, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST }),
      };
      const encoder = device.createCommandEncoder();
      for (const name of ['nodes', 'child', 'thresh'] as const) encoder.copyBufferToBuffer(this.#buffers[name], 0, out[name], 0, sizes[name]);
      device.queue.submit([encoder.finish()]);
      return out;
    });
    try {
      return {
        nodes: new Uint32Array(await this.#read(staging.nodes, sizes.nodes), 0, nodeCount * NODE_WORDS),
        child: new Uint32Array(await this.#read(staging.child, sizes.child), 0, edgeCount),
        thresh: new Uint32Array(await this.#read(staging.thresh, sizes.thresh), 0, edgeCount),
      };
    } finally {
      for (const b of Object.values(staging)) b.destroy();
    }
  }

  destroy(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    for (const b of Object.values(this.#buffers)) b.destroy();
  }

  #assertUsable(): void {
    if (this.#disposed) throw new GpuParticleError('disposed', 'The selector was destroyed');
    if (this.#lost !== null) throw new GpuParticleError('device-lost', `The device was lost (${this.#lost})`);
  }

  async #read(buffer: GpuBufferLike, size: number): Promise<ArrayBuffer> {
    try {
      await buffer.mapAsync(MAP_MODE_READ, 0, size);
    } catch (error) {
      if (this.#lost !== null) throw new GpuParticleError('device-lost', `The device was lost during readback (${this.#lost})`, { cause: error });
      throw new GpuParticleError('readback-failed', `Mapping a particle result buffer failed: ${(error as Error).message}`, { cause: error });
    }
    const copy = buffer.getMappedRange(0, size).slice(0);
    buffer.unmap();
    return copy;
  }

  async #scoped<T>(what: string, work: () => T): Promise<T> {
    try {
      return await withErrorScopes(this.device, what, work);
    } catch (error) {
      if (error instanceof GpuParticleError || error instanceof PmctsError) throw error;
      throw new GpuParticleError('webgpu-error', (error as Error).message, { cause: error });
    }
  }
}

function bytes(array: Uint32Array, start: number, end: number): Uint8Array {
  return new Uint8Array(array.buffer, array.byteOffset + start * 4, (end - start) * 4);
}
