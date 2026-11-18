/**
 * Structural WebGPU types, device acquisition, limit checks, and error-scope handling for the selection host
 * (docs/MILESTONE2_GPU_SELECTION_SPEC.md §2, §3.2, §5)
 *
 * The library is compiled without DOM or WebGPU typings, so it depends only on these structural subsets
 * A browser GPUDevice and a dawn.node GPUDevice are both assignable to GpuDeviceLike; a type-level test checks this against the DOM lib
 * Handles the host never inspects (bind group layouts, command buffers) are typed as unknown
 */

import { GpuSelectionError } from './errors.js';
import { SELECT_WORKGROUP_MEMORY_BYTES, SELECT_WORKGROUP_SIZE } from './select.wgsl.js';

/** GPUBufferUsage flag values from the WebGPU specification */
export const BUFFER_USAGE = Object.freeze({
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
});

/** GPUMapMode.READ */
export const MAP_MODE_READ = 0x0001;

export interface GpuBufferLike {
  readonly size: number;
  readonly usage: number;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  destroy(): void;
}

export interface GpuBufferDescriptorLike {
  size: number;
  usage: number;
  mappedAtCreation?: boolean;
  label?: string;
}

export interface GpuCompilationMessageLike {
  readonly type: string;
  readonly message: string;
  readonly lineNum: number;
  readonly linePos: number;
}

export interface GpuShaderModuleLike {
  getCompilationInfo(): Promise<{ readonly messages: readonly GpuCompilationMessageLike[] }>;
}

export interface GpuComputePipelineLike {
  getBindGroupLayout(index: number): unknown;
}

export interface GpuComputePassLike {
  setPipeline(pipeline: GpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  copyBufferToBuffer(source: GpuBufferLike, sourceOffset: number, destination: GpuBufferLike, destinationOffset: number, size: number): void;
  finish(): unknown;
}

export interface GpuQueueLike {
  writeBuffer(buffer: GpuBufferLike, bufferOffset: number, data: Uint8Array): void;
  submit(commandBuffers: Iterable<unknown>): void;
}

export interface GpuErrorLike {
  readonly message: string;
}

export interface GpuDeviceLostInfoLike {
  readonly reason: string;
  readonly message: string;
}

/** The device limits the selection host reads */
export interface GpuLimitsLike {
  readonly maxStorageBuffersPerShaderStage: number;
  readonly maxUniformBuffersPerShaderStage: number;
  readonly maxBindingsPerBindGroup: number;
  readonly maxComputeInvocationsPerWorkgroup: number;
  readonly maxComputeWorkgroupSizeX: number;
  readonly maxComputeWorkgroupStorageSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxBufferSize: number;
}

export interface GpuDeviceLike {
  readonly limits: GpuLimitsLike;
  readonly queue: GpuQueueLike;
  readonly lost: Promise<GpuDeviceLostInfoLike>;
  createBuffer(descriptor: GpuBufferDescriptorLike): GpuBufferLike;
  createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModuleLike;
  // Descriptor parameters are typed widely enough that the DOM descriptors are assignable to them, which method-parameter
  // bivariance needs; the host always passes layout 'auto', its own shader module, and buffer bindings
  createComputePipeline(descriptor: {
    layout: unknown;
    compute: { module: unknown; entryPoint?: string; constants?: Record<string, number> };
    label?: string;
  }): GpuComputePipelineLike;
  createBindGroup(descriptor: { layout: unknown; entries: Iterable<{ binding: number; resource: unknown }>; label?: string }): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  pushErrorScope(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope(): Promise<GpuErrorLike | null>;
  destroy(): void;
}

export interface GpuAdapterInfoLike {
  readonly vendor: string;
  readonly architecture: string;
  readonly device: string;
  readonly description: string;
  readonly isFallbackAdapter?: boolean;
}

export interface GpuAdapterLike {
  readonly info: GpuAdapterInfoLike;
  requestDevice(): Promise<GpuDeviceLike>;
}

/** navigator.gpu in a browser, or the object returned by dawn.node's create() */
export interface GpuLike {
  requestAdapter(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<GpuAdapterLike | null>;
}

/** Adapter names of known software renderers; requesting WARP crashes dawn.node 0.6.2 (spec §2) */
export const SOFTWARE_ADAPTER_PATTERN = /microsoft basic render|swiftshader|llvmpipe/i;

export interface AcquiredDevice {
  readonly device: GpuDeviceLike;
  readonly adapter: GpuAdapterInfoLike;
  /** The GPU object the device came from, kept reachable for the device's lifetime (see OWNERS) */
  readonly gpu: GpuLike;
}

/**
 * Keeps each acquired device's GPU and adapter objects reachable while the device is
 *
 * dawn.node 0.6.2 segfaults when the GPU object returned by create() is garbage-collected while one of its devices is still used
 * (reproduced on both adapters with --expose-gc; spec §2). A WeakMap entry lives exactly as long as its key, so holding the device,
 * as a GpuSelector does, also holds what it depends on
 */
const OWNERS = new WeakMap<object, { readonly gpu: GpuLike; readonly adapter: GpuAdapterLike }>();

/**
 * Requests an adapter and a device with default limits, rejecting software adapters
 *
 * The caller owns the returned device and must destroy it; a GpuSelector never destroys a device it was given
 * The GPU and adapter objects stay reachable as long as the device is (OWNERS); a caller that injects its own device must keep them alive itself
 *
 * @throws GpuSelectionError with code 'webgpu-unavailable' when there is no adapter, or only a fallback or software one
 * @throws GpuSelectionError with code 'device-limits' when the device cannot run the kernel
 */
export async function acquireSelectionDevice(
  gpu: GpuLike,
  options: { readonly powerPreference?: 'low-power' | 'high-performance' } = {},
): Promise<AcquiredDevice> {
  if (typeof gpu !== 'object' || gpu === null || typeof gpu.requestAdapter !== 'function') {
    throw new GpuSelectionError('webgpu-unavailable', 'WebGPU is not available: no GPU object with requestAdapter was provided');
  }
  const adapter = await gpu.requestAdapter(options.powerPreference === undefined ? {} : { powerPreference: options.powerPreference });
  if (adapter === null) {
    throw new GpuSelectionError('webgpu-unavailable', 'WebGPU is not available: requestAdapter returned no adapter');
  }
  const info = adapter.info;
  const name = `${info.vendor} ${info.architecture} ${info.device} ${info.description}`.trim();
  if (info.isFallbackAdapter === true || SOFTWARE_ADAPTER_PATTERN.test(name)) {
    throw new GpuSelectionError('webgpu-unavailable', `Adapter "${name}" is a software adapter; hardware-backed WebGPU is required`);
  }
  // No requiredLimits: the kernel fits the default limits (§3.2), and checkDeviceLimits confirms it
  const device = await adapter.requestDevice();
  OWNERS.set(device, { gpu, adapter });
  try {
    checkDeviceLimits(device.limits);
  } catch (error) {
    device.destroy();
    throw error;
  }
  return Object.freeze({ device, adapter: info, gpu });
}

/** The fixed requirements of the kernel itself (§3.2); per-buffer sizes are checked where the buffers are made */
const REQUIRED: readonly [keyof GpuLimitsLike, number][] = [
  ['maxStorageBuffersPerShaderStage', 6],
  ['maxUniformBuffersPerShaderStage', 1],
  ['maxBindingsPerBindGroup', 7],
  ['maxComputeInvocationsPerWorkgroup', SELECT_WORKGROUP_SIZE],
  ['maxComputeWorkgroupSizeX', SELECT_WORKGROUP_SIZE],
  ['maxComputeWorkgroupStorageSize', SELECT_WORKGROUP_MEMORY_BYTES],
  ['maxComputeWorkgroupsPerDimension', 1],
  ['maxUniformBufferBindingSize', 32],
];

/** @throws GpuSelectionError with code 'device-limits' naming the first limit that is too small */
export function checkDeviceLimits(limits: GpuLimitsLike): void {
  for (const [name, needed] of REQUIRED) {
    const value = limits[name];
    if (!(typeof value === 'number' && value >= needed)) {
      throw new GpuSelectionError('device-limits', `Device limit ${name} = ${String(value)} is below the ${needed} the selection kernel needs`);
    }
  }
}

/** The largest buffer that can be both created and bound as storage on this device */
export function maxStorageBytes(limits: GpuLimitsLike): number {
  return Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
}

/**
 * Runs work inside validation, out-of-memory, and internal error scopes and throws if any of them caught an error
 *
 * The scopes are popped in reverse order even when work throws, so the device's scope stack is always left balanced
 *
 * @throws GpuSelectionError with code 'webgpu-error' carrying every captured message
 */
export async function withErrorScopes<T>(device: GpuDeviceLike, what: string, work: () => T): Promise<T> {
  device.pushErrorScope('internal');
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let result: T | undefined;
  let thrown: unknown;
  let threw = false;
  try {
    result = work();
  } catch (error) {
    thrown = error;
    threw = true;
  }
  const captured: string[] = [];
  for (const kind of ['validation', 'out-of-memory', 'internal']) {
    const error = await device.popErrorScope();
    if (error !== null) captured.push(`${kind}: ${error.message}`);
  }
  if (captured.length > 0) {
    throw new GpuSelectionError('webgpu-error', `WebGPU reported an error during ${what}: ${captured.join('; ')}`, threw ? { cause: thrown } : undefined);
  }
  if (threw) throw thrown;
  return result as T;
}
