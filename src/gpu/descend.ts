/**
 * Host dispatch of one descent round (docs/MILESTONE3_GPU_DESCENT_SPEC.md §5.2, §6 S2, §11)
 *
 * A GpuDescender owns two pipelines (DIAG off and on) for one device, created synchronously inside error scopes, because
 * createComputePipelineAsync crashes dawn.node 0.6.2 (Milestone 2 spec §2). round() binds the arena, the tables and per-round
 * output buffers, dispatches exactly one 256-thread workgroup, copies status, walks, paths (and diagnostics) to staging,
 * maps them and decodes them. Every per-round buffer is destroyed before round() returns or throws.
 * Nothing here interprets the walks; GpuBatchedMcts validates them against the CPU tree (§7.2).
 */

import type { GpuTreeArena } from './arena.js';
import { BUFFER_USAGE, MAP_MODE_READ, maxStorageBytes, withErrorScopes, type GpuBufferLike, type GpuComputePipelineLike, type GpuDeviceLike, type GpuLimitsLike } from './device.js';
import { GpuDescentError } from './descent-errors.js';
import {
  DESCEND_BINDINGS,
  DESCEND_BINDING_COUNT,
  DESCEND_DIAG_OVERRIDE,
  DESCEND_DIAG_VALUES_PER_EDGE,
  DESCEND_ENTRY_POINT,
  DESCEND_PARAMS_BYTES,
  DESCEND_STORAGE_BUFFERS,
  DESCEND_WGSL,
  DESCEND_WORKGROUP_MEMORY_BYTES,
  DESCEND_WORKGROUP_SIZE,
  DESCENT_STATUS_BYTES,
  WALK_RECORD_BYTES,
} from './descend.wgsl.js';
import type { GpuSelectionTables } from './upload.js';

export interface DescentStatusRecord {
  readonly code: number;
  readonly walksProduced: number;
  readonly failNode: number;
  readonly failDetail: number;
}

export interface WalkRecord {
  readonly pathStart: number;
  readonly pathLength: number;
  readonly leafSlot: number;
  readonly kind: number;
}

export interface DescentRound {
  readonly want: number;
  readonly status: DescentStatusRecord;
  /** The first status.walksProduced records */
  readonly records: readonly WalkRecord[];
  /** Edge slots of every recorded walk (and of a discarded colliding walk), pathCapacity entries */
  readonly paths: Uint32Array;
  readonly pathCapacity: number;
  /** With diagnostics: q, u, score of local edge i at the step stored at path position p, at (p · diagStride + i) · 3 */
  readonly diagnostics: Float32Array | null;
  readonly diagStride: number;
}

export interface RoundOptions {
  readonly want: number;
  readonly maxDepth: number;
  /** Path entries reserved; the host passes want × (deepest node depth + 1), which no walk can exceed */
  readonly pathCapacity: number;
  readonly diagnostics?: boolean;
  /** Revision 1 (§17.3): edge slots walk 0 must follow before selecting; written to paths[0 .. length) before the dispatch */
  readonly prefix?: Uint32Array;
}

const REQUIRED: readonly [keyof GpuLimitsLike, number][] = [
  ['maxStorageBuffersPerShaderStage', DESCEND_STORAGE_BUFFERS],
  ['maxUniformBuffersPerShaderStage', 1],
  ['maxBindingsPerBindGroup', DESCEND_BINDING_COUNT],
  ['maxComputeInvocationsPerWorkgroup', DESCEND_WORKGROUP_SIZE],
  ['maxComputeWorkgroupSizeX', DESCEND_WORKGROUP_SIZE],
  ['maxComputeWorkgroupStorageSize', DESCEND_WORKGROUP_MEMORY_BYTES],
  ['maxComputeWorkgroupsPerDimension', 1],
  ['maxUniformBufferBindingSize', DESCEND_PARAMS_BYTES],
];

/** @throws GpuDescentError 'device-limits' naming the first limit below what the descent kernel needs */
export function checkDescentLimits(limits: GpuLimitsLike): void {
  for (const [name, needed] of REQUIRED) {
    const value = limits[name];
    if (!(typeof value === 'number' && value >= needed)) {
      throw new GpuDescentError('device-limits', `Device limit ${name} = ${String(value)} is below the ${needed} the descent kernel needs`);
    }
  }
}

export class GpuDescender {
  readonly device: GpuDeviceLike;
  readonly #pipelines: { readonly plain: GpuComputePipelineLike; readonly diag: GpuComputePipelineLike };
  #lost: string | null = null;

  private constructor(device: GpuDeviceLike, pipelines: { plain: GpuComputePipelineLike; diag: GpuComputePipelineLike }) {
    this.device = device;
    this.#pipelines = pipelines;
    void device.lost.then((info) => {
      this.#lost = `${info.reason}: ${info.message}`;
    });
  }

  /**
   * Compiles the kernel and creates both pipelines; kernelSource exists only for the D1–D8 mutants of §13.3
   *
   * @throws GpuDescentError 'device-limits' or 'webgpu-error'
   */
  static async create(device: GpuDeviceLike, options: { readonly kernelSource?: string } = {}): Promise<GpuDescender> {
    checkDescentLimits(device.limits);
    const code = options.kernelSource ?? DESCEND_WGSL;
    const module = await scoped(device, 'descent shader compilation', () => device.createShaderModule({ code, label: 'pcz-descend' }));
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) {
      throw new GpuDescentError('webgpu-error', `Descent kernel failed to compile: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
    }
    const pipeline = (diag: boolean) =>
      scoped(device, `descent pipeline creation (DIAG = ${diag})`, () =>
        device.createComputePipeline({
          layout: 'auto',
          compute: { module, entryPoint: DESCEND_ENTRY_POINT, constants: { [DESCEND_DIAG_OVERRIDE]: diag ? 1 : 0 } },
          label: diag ? 'pcz-descend-diag' : 'pcz-descend',
        }),
      );
    const plain = await pipeline(false);
    const diag = await pipeline(true);
    return new GpuDescender(device, { plain, diag });
  }

  /**
   * Runs one round over the arena as it currently is on the GPU (flush first)
   *
   * @throws GpuDescentError 'invalid-options', 'device-lost', 'device-limits', 'webgpu-error' or 'readback-failed'
   */
  async round(arena: GpuTreeArena, tables: GpuSelectionTables, options: RoundOptions): Promise<DescentRound> {
    if (this.#lost !== null) throw new GpuDescentError('device-lost', `The device was lost (${this.#lost})`);
    if (arena.device !== this.device || tables.device !== this.device) throw new GpuDescentError('invalid-options', 'The arena and tables must belong to the descender\'s device');
    if (arena.destroyed || tables.destroyed) throw new GpuDescentError('disposed', 'The arena or tables have been destroyed');
    const { want, maxDepth, pathCapacity } = options;
    for (const [name, value] of [['want', want], ['maxDepth', maxDepth], ['pathCapacity', pathCapacity]] as const) {
      if (!Number.isSafeInteger(value) || value < 1 || value > 0xffffffff) throw new GpuDescentError('invalid-options', `${name} must be a positive u32, received ${String(value)}`);
    }
    const prefix = options.prefix ?? new Uint32Array(0);
    if (prefix.length > pathCapacity) throw new GpuDescentError('invalid-options', `A forced prefix of ${prefix.length} slots does not fit ${pathCapacity} path entries`);
    const diagnostics = options.diagnostics === true;
    const diagStride = diagnostics ? arena.mirror.maxEdgeCount : 0;
    const walkBytes = want * WALK_RECORD_BYTES;
    const pathBytes = pathCapacity * 4;
    const diagBytes = diagnostics ? Math.max(16, pathCapacity * diagStride * DESCEND_DIAG_VALUES_PER_EDGE * 4) : 16;
    const limit = maxStorageBytes(this.device.limits);
    for (const [name, bytes] of [['walk', walkBytes], ['path', pathBytes], ['diagnostics', diagBytes]] as const) {
      if (bytes > limit) throw new GpuDescentError('device-limits', `The ${name} buffer needs ${bytes} bytes, above the storage binding limit ${limit}`);
    }

    const device = this.device;
    const owned: GpuBufferLike[] = [];
    const buffer = (size: number, usage: number, label: string) => {
      const b = device.createBuffer({ size, usage, label });
      owned.push(b);
      return b;
    };
    try {
      const staging = await scoped(device, 'descent dispatch', () => {
        const paramsBuffer = buffer(DESCEND_PARAMS_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 'pcz-descend-params');
        const walksBuffer = buffer(walkBytes, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-descend-walks');
        const pathsBuffer = buffer(pathBytes, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST, 'pcz-descend-paths');
        if (prefix.length > 0) device.queue.writeBuffer(pathsBuffer, 0, new Uint8Array(prefix.buffer, prefix.byteOffset, prefix.byteLength));
        const statusBuffer = buffer(DESCENT_STATUS_BYTES, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-descend-status');
        const diagBuffer = buffer(diagBytes, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-descend-diag');
        const read = {
          status: buffer(DESCENT_STATUS_BYTES, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-descend-status-staging'),
          walks: buffer(walkBytes, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-descend-walks-staging'),
          paths: buffer(pathBytes, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-descend-paths-staging'),
          diag: diagnostics ? buffer(diagBytes, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-descend-diag-staging') : null,
        };
        device.queue.writeBuffer(
          paramsBuffer,
          0,
          encodeDescendParams({
            nodeCount: arena.mirror.nodeCount,
            edgeCount: arena.mirror.edgeCount,
            tableLength: tables.length,
            want,
            maxDepth,
            pathCapacity,
            unvisitedValue32: tables.unvisitedValue32,
            diagStride,
            prefixLength: prefix.length,
          }),
        );
        const pipeline = diagnostics ? this.#pipelines.diag : this.#pipelines.plain;
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: DESCEND_BINDINGS.nodes, resource: { buffer: arena.nodes } },
            { binding: DESCEND_BINDINGS.edges, resource: { buffer: arena.edges } },
            { binding: DESCEND_BINDINGS.tables, resource: { buffer: tables.buffer } },
            { binding: DESCEND_BINDINGS.vl, resource: { buffer: arena.vl } },
            { binding: DESCEND_BINDINGS.params, resource: { buffer: paramsBuffer } },
            { binding: DESCEND_BINDINGS.walks, resource: { buffer: walksBuffer } },
            { binding: DESCEND_BINDINGS.paths, resource: { buffer: pathsBuffer } },
            { binding: DESCEND_BINDINGS.status, resource: { buffer: statusBuffer } },
            { binding: DESCEND_BINDINGS.diag, resource: { buffer: diagBuffer } },
          ],
          label: 'pcz-descend-bindings',
        });
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.end();
        encoder.copyBufferToBuffer(statusBuffer, 0, read.status, 0, DESCENT_STATUS_BYTES);
        encoder.copyBufferToBuffer(walksBuffer, 0, read.walks, 0, walkBytes);
        encoder.copyBufferToBuffer(pathsBuffer, 0, read.paths, 0, pathBytes);
        if (read.diag !== null) encoder.copyBufferToBuffer(diagBuffer, 0, read.diag, 0, diagBytes);
        device.queue.submit([encoder.finish()]);
        return read;
      });

      const status = decodeStatus(await this.#read(staging.status, DESCENT_STATUS_BYTES));
      const walks = await this.#read(staging.walks, walkBytes);
      const paths = new Uint32Array(await this.#read(staging.paths, pathBytes));
      const diag = staging.diag === null ? null : new Float32Array(await this.#read(staging.diag, diagBytes), 0, pathCapacity * diagStride * DESCEND_DIAG_VALUES_PER_EDGE);
      if (!(status.walksProduced <= want)) throw new GpuDescentError('kernel-status', `The kernel reported ${status.walksProduced} walks for want = ${want}`);
      return Object.freeze({
        want,
        status,
        records: Object.freeze(decodeWalks(walks, status.walksProduced)),
        paths,
        pathCapacity,
        diagnostics: diag,
        diagStride,
      });
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  async #read(staging: GpuBufferLike, size: number): Promise<ArrayBuffer> {
    try {
      await staging.mapAsync(MAP_MODE_READ, 0, size);
    } catch (error) {
      if (this.#lost !== null) throw new GpuDescentError('device-lost', `The device was lost during readback (${this.#lost})`, { cause: error });
      throw new GpuDescentError('readback-failed', `Mapping a descent result buffer failed: ${(error as Error).message}`, { cause: error });
    }
    const copy = staging.getMappedRange(0, size).slice(0);
    staging.unmap();
    return copy;
  }
}

/** withErrorScopes with its GpuSelectionError mapped to the descent error type */
async function scoped<T>(device: GpuDeviceLike, what: string, work: () => T): Promise<T> {
  try {
    return await withErrorScopes(device, what, work);
  } catch (error) {
    if (error instanceof GpuDescentError) throw error;
    throw new GpuDescentError('webgpu-error', (error as Error).message, { cause: error });
  }
}

export interface DescendParams {
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly tableLength: number;
  readonly want: number;
  readonly maxDepth: number;
  readonly pathCapacity: number;
  readonly unvisitedValue32: number;
  readonly diagStride: number;
  readonly prefixLength?: number;
}

/** DescendParams (§3.3, §17.3), little-endian */
export function encodeDescendParams(p: DescendParams): Uint8Array {
  const bytes = new Uint8Array(DESCEND_PARAMS_BYTES);
  const view = new DataView(bytes.buffer);
  [p.nodeCount, p.edgeCount, p.tableLength, p.want, p.maxDepth, p.pathCapacity].forEach((w, i) => view.setUint32(4 * i, w, true));
  view.setFloat32(24, p.unvisitedValue32, true);
  view.setUint32(28, p.diagStride, true);
  view.setUint32(32, p.prefixLength ?? 0, true);
  return bytes;
}

export function decodeStatus(bytes: ArrayBuffer): DescentStatusRecord {
  const v = new DataView(bytes);
  return Object.freeze({ code: v.getUint32(0, true), walksProduced: v.getUint32(4, true), failNode: v.getUint32(8, true), failDetail: v.getUint32(12, true) });
}

export function decodeWalks(bytes: ArrayBuffer, count: number): WalkRecord[] {
  if (bytes.byteLength < count * WALK_RECORD_BYTES) throw new GpuDescentError('readback-failed', `Expected ${count} walk records, read ${bytes.byteLength} bytes`);
  const v = new DataView(bytes);
  const out: WalkRecord[] = [];
  for (let i = 0; i < count; i++) {
    const w = (k: number) => v.getUint32(i * WALK_RECORD_BYTES + 4 * k, true);
    out.push(Object.freeze({ pathStart: w(0), pathLength: w(1), leafSlot: w(2), kind: w(3) }));
  }
  return out;
}
