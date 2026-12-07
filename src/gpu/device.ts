// Structural subsets of the WebGPU types, so the library compiles without DOM or WebGPU typings, and the helpers every kernel host shares
// A browser GPUDevice and a dawn.node GPUDevice both satisfy GpuDeviceLike (test/device-types.test.ts)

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
export const STORAGE_USAGE = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST;

/** The bits of x as a float32, for a u32 uniform word */
export const f32Bits = (x: number): number => new Uint32Array(Float32Array.of(x).buffer)[0]!;
const MAX_WORKGROUPS = 65535;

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
  onSubmittedWorkDone(): Promise<void>;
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
  if (typeof gpu?.requestAdapter !== 'function') throw new Error('WebGPU is not available: no GPU object with requestAdapter was provided');
  const adapter = await gpu.requestAdapter(options.powerPreference === undefined ? {} : { powerPreference: options.powerPreference });
  if (adapter === null) throw new Error('WebGPU is not available: requestAdapter returned no adapter');
  const info = adapter.info;
  const name = `${info.vendor} ${info.architecture} ${info.device} ${info.description}`.trim();
  if (info.isFallbackAdapter === true || SOFTWARE_ADAPTER_PATTERN.test(name)) {
    throw new Error(`Adapter "${name}" is a software adapter; hardware-backed WebGPU is required`);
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
    throw new Error(`WebGPU reported an error during ${what}: ${captured.join('; ')}`, threw ? { cause: thrown } : undefined);
  }
  if (threw) throw thrown;
  return result as T;
}

// Compiles code once and creates one pipeline per entry point, with the code's override constants; synchronously, because
// createComputePipelineAsync crashes dawn.node 0.6.2
export async function compileKernels<E extends string>(
  device: GpuDeviceLike,
  code: string,
  label: string,
  entryPoints: readonly E[],
  constants: Readonly<Record<string, number>> = {},
): Promise<Record<E, GpuComputePipelineLike>> {
  const module = await withErrorScopes(device, `${label} shader compilation`, () => device.createShaderModule({ code, label }));
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length > 0) throw new Error(`${label} failed to compile: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
  const pipelines = {} as Record<E, GpuComputePipelineLike>;
  for (const entryPoint of entryPoints) {
    pipelines[entryPoint] = await withErrorScopes(device, `pipeline ${entryPoint}`, () =>
      device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, constants }, label: `${label}-${entryPoint}` }),
    );
  }
  return pipelines;
}

// Zero-sized buffers cannot be bound, so an empty one still gets a word
export function createBuffer(device: GpuDeviceLike, bytes: number, label: string, usage = STORAGE_USAGE): GpuBufferLike {
  const size = Math.max(4, Math.ceil(bytes / 4) * 4);
  if (size > maxStorageBytes(device.limits)) throw new Error(`${label} needs ${size} bytes, above this device's storage buffer limit`);
  return device.createBuffer({ size, usage, label });
}

export function upload(device: GpuDeviceLike, words: Uint32Array, label: string): GpuBufferLike {
  const buffer = createBuffer(device, words.byteLength, label);
  device.queue.writeBuffer(buffer, 0, new Uint8Array(words.buffer, words.byteOffset, words.byteLength));
  return buffer;
}

// The first words of each buffer, through one staging buffer and one map; waits for every earlier submission that writes them
export async function readBuffers<const P extends readonly (readonly [GpuBufferLike, number])[]>(
  device: GpuDeviceLike,
  parts: P,
): Promise<{ -readonly [K in keyof P]: Uint32Array }> {
  const offsets: number[] = [];
  let total = 0;
  for (const [, words] of parts) {
    offsets.push(total);
    total += words;
  }
  const staging = createBuffer(device, total * 4, 'pcz-staging', BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST);
  try {
    const encoder = device.createCommandEncoder();
    parts.forEach(([buffer, words], i) => {
      if (words > 0) encoder.copyBufferToBuffer(buffer, 0, staging, offsets[i]! * 4, words * 4);
    });
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(MAP_MODE_READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    return parts.map(([, words], i) => new Uint32Array(copy, offsets[i]! * 4, words)) as unknown as { -readonly [K in keyof P]: Uint32Array };
  } finally {
    staging.destroy();
  }
}

export async function readBuffer(device: GpuDeviceLike, buffer: GpuBufferLike, words: number): Promise<Uint32Array> {
  const [copy] = await readBuffers(device, [[buffer, words]]);
  return copy;
}

// One compute pass over bind group 0, given as (binding, buffer) pairs
export async function dispatch(device: GpuDeviceLike, pipeline: GpuComputePipelineLike, workgroups: number, bindings: readonly (readonly [number, GpuBufferLike])[]): Promise<void> {
  if (workgroups > MAX_WORKGROUPS) throw new Error(`${workgroups} workgroups exceed the ${MAX_WORKGROUPS} one dispatch allows`);
  await withErrorScopes(device, 'dispatch', () => {
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups);
    pass.end();
    device.queue.submit([encoder.finish()]);
  });
}
