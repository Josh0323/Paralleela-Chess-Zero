/**
 * Host dispatch of the batched selection kernel (docs/MILESTONE2_GPU_SELECTION_SPEC.md §4–§5)
 *
 * A GpuSelector owns two compute pipelines for one device: one with DIAG = false and one with DIAG = true
 * They are created synchronously inside error scopes, because createComputePipelineAsync crashes dawn.node 0.6.2 (spec §2)
 *
 * select() checks every precondition before it touches the GPU, then for each chunk of at most 2^22 requests:
 * writes the requests and Params, binds the seven buffers of §3.2, dispatches a gridWidth × gridHeight grid of 256-thread workgroups,
 * copies the results (and diagnostics) to staging buffers, maps them, and decodes them
 * Every per-call buffer is destroyed before select() returns or throws; the snapshot and tables are only read
 * Nothing here falls back to the CPU: every failure is a GpuSelectionError
 */

import {
  BUFFER_USAGE,
  MAP_MODE_READ,
  checkDeviceLimits,
  maxStorageBytes,
  withErrorScopes,
  type GpuBufferLike,
  type GpuComputePipelineLike,
  type GpuDeviceLike,
} from './device.js';
import { GpuSelectionError } from './errors.js';
import {
  DIAG_VALUES_PER_EDGE,
  PARAMS_BYTES,
  SELECT_BINDINGS,
  SELECT_DIAG_OVERRIDE,
  SELECT_ENTRY_POINT,
  SELECT_RESULT_BYTES,
  SELECT_WGSL,
} from './select.wgsl.js';
import type { GpuSelectionTables, GpuTreeSnapshot } from './upload.js';

/** Most requests in one dispatch (§5) */
export const MAX_REQUESTS_PER_DISPATCH = 2 ** 22;

/** One decoded SelectResult (§4) */
export interface GpuSelectionResult {
  readonly status: number;
  readonly localIndex: number;
  readonly edgeSlot: number;
  readonly child: number;
  readonly parentVisits: number;
  readonly moveKey: number;
}

export interface GpuSelectionBatch {
  /** One result per request, in request order */
  readonly results: readonly GpuSelectionResult[];
  /** With diagnostics: q, u, score for request r and local edge i at (r · diagStride + i) · 3; otherwise null */
  readonly diagnostics: Float32Array | null;
  readonly diagStride: number;
  /** The grid of each dispatch, for checking the dispatch shape */
  readonly dispatches: readonly { readonly requests: number; readonly gridWidth: number; readonly gridHeight: number }[];
}

export interface SelectOptions {
  readonly diagnostics?: boolean;
}

/** Splits count requests into a 2D grid: gridWidth = min(count, maxPerDimension), gridHeight = ceil(count / gridWidth) */
export function dispatchGrid(count: number, maxPerDimension: number): { gridWidth: number; gridHeight: number } {
  const gridWidth = Math.min(count, maxPerDimension);
  const gridHeight = Math.ceil(count / gridWidth);
  if (gridHeight > maxPerDimension) {
    throw new GpuSelectionError('device-limits', `${count} requests need a ${gridWidth} × ${gridHeight} grid, beyond maxComputeWorkgroupsPerDimension ${maxPerDimension}`);
  }
  return { gridWidth, gridHeight };
}

export class GpuSelector {
  readonly device: GpuDeviceLike;
  readonly #pipelines: { readonly plain: GpuComputePipelineLike; readonly diag: GpuComputePipelineLike };
  #lost: string | null = null;
  #disposed = false;

  private constructor(device: GpuDeviceLike, pipelines: { plain: GpuComputePipelineLike; diag: GpuComputePipelineLike }) {
    this.device = device;
    this.#pipelines = pipelines;
    void device.lost.then((info) => {
      this.#lost = `${info.reason}: ${info.message}`;
    });
  }

  /**
   * Compiles the kernel and creates both pipelines on device; the device stays owned by the caller
   *
   * @throws GpuSelectionError with code 'device-limits' when the device cannot run the kernel,
   *         or 'webgpu-error' for compilation errors or a pipeline that fails validation
   */
  static async create(device: GpuDeviceLike, options: { readonly kernelSource?: string } = {}): Promise<GpuSelector> {
    checkDeviceLimits(device.limits);
    // kernelSource exists only for the P4 negative controls (spec §9.3), which run mutated kernels through this same host path;
    // every production caller uses the default, the normative kernel
    const code = options.kernelSource ?? SELECT_WGSL;
    const module = await withErrorScopes(device, 'shader compilation', () => device.createShaderModule({ code, label: 'pcz-select' }));
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) {
      throw new GpuSelectionError('webgpu-error', `Selection kernel failed to compile: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
    }
    const pipeline = (diag: boolean) =>
      withErrorScopes(device, `pipeline creation (DIAG = ${diag})`, () =>
        device.createComputePipeline({
          layout: 'auto',
          compute: { module, entryPoint: SELECT_ENTRY_POINT, constants: { [SELECT_DIAG_OVERRIDE]: diag ? 1 : 0 } },
          label: diag ? 'pcz-select-diag' : 'pcz-select',
        }),
      );
    const plain = await pipeline(false);
    const diag = await pipeline(true);
    return new GpuSelector(device, { plain, diag });
  }

  get disposed(): boolean {
    return this.#disposed;
  }

  /** Releases the selector; pipelines need no explicit destruction, and the device is not destroyed */
  dispose(): void {
    this.#disposed = true;
  }

  /**
   * Selects the best outgoing edge of each requested node
   *
   * A node index that is a valid u32 but not a node of the snapshot is a well-formed request and yields status INVALID_NODE (§4)
   *
   * @throws GpuSelectionError with code 'invalid-request', 'resource-destroyed', 'device-lost', 'device-limits', 'webgpu-error', or 'readback-failed'
   */
  async select(
    snapshot: GpuTreeSnapshot,
    tables: GpuSelectionTables,
    nodes: Uint32Array | readonly number[],
    options: SelectOptions = {},
  ): Promise<GpuSelectionBatch> {
    this.#checkUsable();
    if (snapshot.device !== this.device || tables.device !== this.device) {
      throw new GpuSelectionError('invalid-request', 'The snapshot and tables must be uploaded to the selector\'s own device');
    }
    if (snapshot.destroyed) throw new GpuSelectionError('resource-destroyed', 'The snapshot has been destroyed');
    if (tables.destroyed) throw new GpuSelectionError('resource-destroyed', 'The tables have been destroyed');
    if (tables.length < snapshot.maxVisitSum + 1) {
      throw new GpuSelectionError(
        'invalid-request',
        `Tables cover n < ${tables.length}, but the snapshot has visit sums up to ${snapshot.maxVisitSum}; build them with length ≥ ${snapshot.maxVisitSum + 1}`,
      );
    }
    const requests = toRequestIndices(nodes);
    const diagnostics = options.diagnostics === true;
    const diagStride = diagnostics ? snapshot.maxEdgeCount : 0;
    const limits = this.device.limits;
    const storageLimit = maxStorageBytes(limits);

    // Chunk so that every per-dispatch buffer fits the device, and refuse rather than truncate when even one request cannot
    const perRequestBytes = Math.max(SELECT_RESULT_BYTES, 4, diagnostics ? 4 * DIAG_VALUES_PER_EDGE * diagStride : 0);
    if (perRequestBytes > storageLimit) {
      throw new GpuSelectionError('device-limits', `One request needs ${perRequestBytes} bytes of diagnostics, above the storage binding limit ${storageLimit}`);
    }
    const chunkSize = Math.min(MAX_REQUESTS_PER_DISPATCH, Math.floor(storageLimit / perRequestBytes), limits.maxComputeWorkgroupsPerDimension ** 2);

    const results: GpuSelectionResult[] = [];
    const diagValues = diagnostics ? new Float32Array(requests.length * diagStride * DIAG_VALUES_PER_EDGE) : null;
    const dispatches: { requests: number; gridWidth: number; gridHeight: number }[] = [];
    for (let start = 0; start < requests.length; start += chunkSize) {
      // A device lost between chunks stops the call instead of returning a partial batch
      this.#checkUsable();
      if (snapshot.destroyed || tables.destroyed) throw new GpuSelectionError('resource-destroyed', 'The snapshot or tables were destroyed during the call');
      const chunk = requests.subarray(start, Math.min(requests.length, start + chunkSize));
      const grid = dispatchGrid(chunk.length, limits.maxComputeWorkgroupsPerDimension);
      dispatches.push({ requests: chunk.length, ...grid });
      const { decoded, diag } = await this.#dispatch(snapshot, tables, chunk, grid, diagStride, diagnostics);
      // A loop rather than push(...decoded): spreading hundreds of thousands of results overflows the call stack (found by G6)
      for (const result of decoded) results.push(result);
      if (diagValues !== null && diag !== null) diagValues.set(diag, start * diagStride * DIAG_VALUES_PER_EDGE);
    }
    return Object.freeze({
      results: Object.freeze(results),
      diagnostics: diagValues,
      diagStride,
      dispatches: Object.freeze(dispatches.map((d) => Object.freeze(d))),
    });
  }

  async #dispatch(
    snapshot: GpuTreeSnapshot,
    tables: GpuSelectionTables,
    chunk: Uint32Array,
    grid: { gridWidth: number; gridHeight: number },
    diagStride: number,
    diagnostics: boolean,
  ): Promise<{ decoded: GpuSelectionResult[]; diag: Float32Array | null }> {
    const device = this.device;
    const count = chunk.length;
    const resultBytes = count * SELECT_RESULT_BYTES;
    const diagBytes = diagnostics ? Math.max(16, count * diagStride * DIAG_VALUES_PER_EDGE * 4) : 16;
    const owned: GpuBufferLike[] = [];
    const buffer = (size: number, usage: number, label: string) => {
      const b = device.createBuffer({ size, usage, label });
      owned.push(b);
      return b;
    };
    try {
      const staging = await withErrorScopes(device, 'selection dispatch', () => {
        const requestBuffer = buffer(count * 4, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 'pcz-requests');
        const paramsBuffer = buffer(PARAMS_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 'pcz-params');
        const diagBuffer = buffer(diagBytes, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-diag');
        const resultBuffer = buffer(resultBytes, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-results');
        const resultStaging = buffer(resultBytes, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-results-staging');
        const diagStaging = diagnostics ? buffer(diagBytes, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-diag-staging') : null;

        device.queue.writeBuffer(requestBuffer, 0, new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength));
        device.queue.writeBuffer(paramsBuffer, 0, encodeParams(snapshot.nodeCount, tables, count, grid.gridWidth, diagStride));

        const pipeline = diagnostics ? this.#pipelines.diag : this.#pipelines.plain;
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: SELECT_BINDINGS.nodes, resource: { buffer: snapshot.nodes } },
            { binding: SELECT_BINDINGS.edges, resource: { buffer: snapshot.edges } },
            { binding: SELECT_BINDINGS.tables, resource: { buffer: tables.buffer } },
            { binding: SELECT_BINDINGS.requests, resource: { buffer: requestBuffer } },
            { binding: SELECT_BINDINGS.params, resource: { buffer: paramsBuffer } },
            { binding: SELECT_BINDINGS.diag, resource: { buffer: diagBuffer } },
            { binding: SELECT_BINDINGS.results, resource: { buffer: resultBuffer } },
          ],
          label: 'pcz-select-bindings',
        });
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(grid.gridWidth, grid.gridHeight, 1);
        pass.end();
        encoder.copyBufferToBuffer(resultBuffer, 0, resultStaging, 0, resultBytes);
        if (diagStaging !== null) encoder.copyBufferToBuffer(diagBuffer, 0, diagStaging, 0, diagBytes);
        device.queue.submit([encoder.finish()]);
        return { resultStaging, diagStaging };
      });

      const decoded = decodeResults(await this.#read(staging.resultStaging, resultBytes), count);
      const diag = staging.diagStaging === null ? null : new Float32Array(await this.#read(staging.diagStaging, diagBytes), 0, count * diagStride * DIAG_VALUES_PER_EDGE);
      return { decoded, diag };
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  async #read(staging: GpuBufferLike, size: number): Promise<ArrayBuffer> {
    try {
      await staging.mapAsync(MAP_MODE_READ, 0, size);
    } catch (error) {
      if (this.#lost !== null) throw new GpuSelectionError('device-lost', `The device was lost during readback (${this.#lost})`, { cause: error });
      throw new GpuSelectionError('readback-failed', `Mapping a result buffer failed: ${(error as Error).message}`, { cause: error });
    }
    const copy = staging.getMappedRange(0, size).slice(0);
    staging.unmap();
    return copy;
  }

  #checkUsable(): void {
    if (this.#disposed) throw new GpuSelectionError('resource-destroyed', 'The selector has been disposed');
    if (this.#lost !== null) throw new GpuSelectionError('device-lost', `The device was lost (${this.#lost})`);
  }
}

/** Validates request indices as u32 values without truncation; a Uint32Array is used as given */
function toRequestIndices(nodes: Uint32Array | readonly number[]): Uint32Array {
  if (nodes instanceof Uint32Array) return nodes;
  if (!Array.isArray(nodes)) throw new GpuSelectionError('invalid-request', 'Requests must be a Uint32Array or an array of node indices');
  const out = new Uint32Array(nodes.length);
  nodes.forEach((n, i) => {
    if (!Number.isInteger(n) || n < 0 || n > 0xffffffff) {
      throw new GpuSelectionError('invalid-request', `Request ${i} is ${String(n)}, which is not a u32 node index`);
    }
    out[i] = n;
  });
  return out;
}

/** Params (§3.1), little-endian */
export function encodeParams(nodeCount: number, tables: Pick<GpuSelectionTables, 'length' | 'unvisitedValue32'>, requestCount: number, gridWidth: number, diagStride: number): Uint8Array {
  const bytes = new Uint8Array(PARAMS_BYTES);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, nodeCount, true);
  view.setUint32(4, tables.length, true);
  view.setUint32(8, requestCount, true);
  view.setUint32(12, gridWidth, true);
  view.setFloat32(16, tables.unvisitedValue32, true);
  view.setUint32(20, diagStride, true);
  return bytes;
}

/** SelectResult records (§3.1), little-endian */
export function decodeResults(bytes: ArrayBuffer, count: number): GpuSelectionResult[] {
  if (bytes.byteLength < count * SELECT_RESULT_BYTES) {
    throw new GpuSelectionError('readback-failed', `Expected ${count * SELECT_RESULT_BYTES} result bytes, read ${bytes.byteLength}`);
  }
  const view = new DataView(bytes);
  const out: GpuSelectionResult[] = [];
  for (let r = 0; r < count; r++) {
    const w = (k: number) => view.getUint32(r * SELECT_RESULT_BYTES + 4 * k, true);
    out.push(Object.freeze({ status: w(0), localIndex: w(1), edgeSlot: w(2), child: w(3), parentVisits: w(4), moveKey: w(5) }));
  }
  return out;
}
