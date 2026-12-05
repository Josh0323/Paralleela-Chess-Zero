// Structural subsets of the WebGPU types, so the library compiles without DOM or WebGPU typings
// A browser GPUDevice and a dawn.node GPUDevice both satisfy GpuDeviceLike (test/gpu-cpu/device-types.test.ts)

import { GpuSelectionError } from './errors.js';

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

export interface GpuLimitsLike {
  readonly maxStorageBufferBindingSize: number;
  readonly maxBufferSize: number;
}

export interface GpuFeaturesLike {
  has(name: string): boolean;
}

export interface GpuDeviceLike {
  readonly limits: GpuLimitsLike;
  readonly features?: GpuFeaturesLike;
  readonly queue: GpuQueueLike;
  readonly lost: Promise<GpuDeviceLostInfoLike>;
  createBuffer(descriptor: GpuBufferDescriptorLike): GpuBufferLike;
  createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModuleLike;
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
  readonly features?: GpuFeaturesLike;
  requestDevice(descriptor?: { requiredFeatures?: Iterable<string> }): Promise<GpuDeviceLike>;
}

// navigator.gpu in a browser, or dawn.node's create()
export interface GpuLike {
  requestAdapter(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<GpuAdapterLike | null>;
}

// Software renderers; requesting WARP crashes dawn.node 0.6.2
export const SOFTWARE_ADAPTER_PATTERN = /microsoft basic render|swiftshader|llvmpipe/i;

export interface AcquiredDevice {
  readonly device: GpuDeviceLike;
  readonly adapter: GpuAdapterInfoLike;
  readonly gpu: GpuLike;
}

// dawn.node 0.6.2 segfaults if the GPU object is collected while one of its devices is in use, so the device keeps it reachable
const OWNERS = new WeakMap<object, { readonly gpu: GpuLike; readonly adapter: GpuAdapterLike }>();

// Rejects software adapters; optional features the adapter lacks are left out, so check device.features. The caller destroys the device
export async function acquireDevice(
  gpu: GpuLike,
  options: { readonly powerPreference?: 'low-power' | 'high-performance'; readonly optionalFeatures?: readonly string[] } = {},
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
  const features = (options.optionalFeatures ?? []).filter((name) => adapter.features?.has(name) === true);
  const device = await (features.length === 0 ? adapter.requestDevice() : adapter.requestDevice({ requiredFeatures: features }));
  OWNERS.set(device, { gpu, adapter });
  return Object.freeze({ device, adapter: info, gpu });
}

// The largest buffer that can be both created and bound as storage
export function maxStorageBytes(limits: GpuLimitsLike): number {
  return Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
}

// Pops the scopes even when work throws, so the device's scope stack stays balanced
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
