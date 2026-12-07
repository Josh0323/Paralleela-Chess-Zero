// Helpers the kernel hosts share, for a browser or dawn.node GPUDevice

// The DOM lib has no GPUBufferUsage or GPUMapMode, and those globals don't exist without WebGPU
export const BUFFER_USAGE = Object.freeze({ MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80, QUERY_RESOLVE: 0x200 });
export const MAP_MODE_READ = 0x1;

/** The bits of x as a float32, for a u32 uniform word */
export const f32Bits = (x: number): number => new Uint32Array(Float32Array.of(x).buffer)[0]!;
const MAX_WORKGROUPS = 65535;

// Software renderers; requesting WARP crashes dawn.node 0.6.2
const SOFTWARE_ADAPTER = /microsoft basic render|swiftshader|llvmpipe/i;

// Keeps each device's GPU object alive: dawn.node 0.6.2 segfaults if it is collected first
const OWNERS = new WeakMap<GPUDevice, { readonly gpu: GPU; readonly adapter: GPUAdapter }>();

// Rejects software adapters and skips optional features the adapter lacks, so check device.features
export async function acquireDevice(
  gpu: GPU | undefined,
  options: { readonly powerPreference?: GPUPowerPreference; readonly optionalFeatures?: readonly GPUFeatureName[] } = {},
): Promise<GPUDevice> {
  if (typeof gpu?.requestAdapter !== 'function') throw new Error('WebGPU is not available: no GPU object with requestAdapter was provided');
  const adapter = await gpu.requestAdapter(options.powerPreference === undefined ? {} : { powerPreference: options.powerPreference });
  if (adapter === null) throw new Error('WebGPU is not available: requestAdapter returned no adapter');
  const info = adapter.info;
  const name = `${info.vendor} ${info.architecture} ${info.device} ${info.description}`.trim();
  if ((info as { isFallbackAdapter?: boolean }).isFallbackAdapter === true || SOFTWARE_ADAPTER.test(name)) {
    throw new Error(`Adapter "${name}" is a software adapter; hardware-backed WebGPU is required`);
  }
  const requiredFeatures = (options.optionalFeatures ?? []).filter((feature) => adapter.features.has(feature));
  const device = await adapter.requestDevice(requiredFeatures.length === 0 ? {} : { requiredFeatures });
  OWNERS.set(device, { gpu, adapter });
  return device;
}

// The largest buffer that can be both created and bound as storage
export function maxStorageBytes(limits: GPUSupportedLimits): number {
  return Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
}

// Pops the scopes even when work throws, so the device's scope stack stays balanced
export async function withErrorScopes<T>(device: GPUDevice, what: string, work: () => T): Promise<T> {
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

// Synchronous, since createComputePipelineAsync crashes dawn.node 0.6.2
export async function compileKernels<E extends string>(
  device: GPUDevice,
  code: string,
  label: string,
  entryPoints: readonly E[],
  constants: Readonly<Record<string, number>> = {},
): Promise<Record<E, GPUComputePipeline>> {
  const module = await withErrorScopes(device, `${label} shader compilation`, () => device.createShaderModule({ code, label }));
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length > 0) throw new Error(`${label} failed to compile: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
  const pipelines = {} as Record<E, GPUComputePipeline>;
  for (const entryPoint of entryPoints) {
    pipelines[entryPoint] = await withErrorScopes(device, `pipeline ${entryPoint}`, () =>
      device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, constants }, label: `${label}-${entryPoint}` }),
    );
  }
  return pipelines;
}

// Zero-sized buffers cannot be bound, so an empty one still gets a word
export function createBuffer(
  device: GPUDevice,
  bytes: number,
  label: string,
  usage: GPUBufferUsageFlags = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST,
): GPUBuffer {
  const size = Math.max(4, Math.ceil(bytes / 4) * 4);
  if (size > maxStorageBytes(device.limits)) throw new Error(`${label} needs ${size} bytes, above this device's storage buffer limit`);
  return device.createBuffer({ size, usage, label });
}

export function upload(device: GPUDevice, words: Uint32Array, label: string): GPUBuffer {
  const buffer = createBuffer(device, words.byteLength, label);
  device.queue.writeBuffer(buffer, 0, words);
  return buffer;
}

// Reads the first words of each buffer through one staging buffer
export async function readBuffers<const P extends readonly (readonly [GPUBuffer, number])[]>(
  device: GPUDevice,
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

export async function readBuffer(device: GPUDevice, buffer: GPUBuffer, words: number): Promise<Uint32Array> {
  const [copy] = await readBuffers(device, [[buffer, words]]);
  return copy;
}

// One compute pass over bind group 0, given as (binding, buffer) pairs
export async function dispatch(device: GPUDevice, pipeline: GPUComputePipeline, workgroups: number, bindings: readonly (readonly [number, GPUBuffer])[]): Promise<void> {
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
