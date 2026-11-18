/**
 * A recording mock of the WebGPU subset used by src/gpu, for host-side unit tests only
 *
 * It enforces the buffer-usage rules the host relies on (no writes or copies into a buffer without COPY_DST, mapping only MAP_READ buffers,
 * no use of destroyed buffers) and WebGPU error-scope semantics, and it lets tests inject failures
 * It does NOT emulate the kernel: on each dispatch a test hook writes whatever result bytes the test wants
 * These tests therefore check the host's behavior, never CPU/GPU selection parity
 */

import { BUFFER_USAGE, type GpuDeviceLike, type GpuLimitsLike } from '../../src/gpu/device.js';

export const DEFAULT_LIMITS: GpuLimitsLike = Object.freeze({
  maxStorageBuffersPerShaderStage: 8,
  maxUniformBuffersPerShaderStage: 12,
  maxBindingsPerBindGroup: 1000,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
  maxComputeWorkgroupStorageSize: 16384,
  maxComputeWorkgroupsPerDimension: 65535,
  maxStorageBufferBindingSize: 134217728,
  maxUniformBufferBindingSize: 65536,
  maxBufferSize: 268435456,
});

type Filter = 'validation' | 'out-of-memory' | 'internal';

export class MockBuffer {
  readonly size: number;
  readonly usage: number;
  readonly label: string;
  readonly data: Uint8Array;
  destroyed = false;
  mapped: boolean;
  /** Every queue write or copy that targeted this buffer after creation */
  readonly writes: string[] = [];
  readonly #device: MockDevice;

  constructor(device: MockDevice, size: number, usage: number, mappedAtCreation: boolean, label: string) {
    this.#device = device;
    this.size = size;
    this.usage = usage;
    this.label = label;
    this.data = new Uint8Array(size);
    this.mapped = mappedAtCreation;
  }

  getMappedRange(offset = 0, size = this.size - offset): ArrayBuffer {
    if (!this.mapped || this.destroyed) throw new Error(`getMappedRange on ${this.label}, which is not mapped`);
    // Like WebGPU, the whole-buffer range is the live mapping, so writes through it reach the buffer
    if (offset === 0 && size === this.size) return this.data.buffer as ArrayBuffer;
    return this.data.buffer.slice(offset, offset + size) as ArrayBuffer;
  }

  unmap(): void {
    this.mapped = false;
  }

  async mapAsync(mode: number): Promise<void> {
    if (this.#device.failMap !== null) throw new Error(this.#device.failMap);
    if (this.#device.lostWith !== null) throw new Error('device lost');
    if (this.destroyed || (this.usage & BUFFER_USAGE.MAP_READ) === 0 || mode !== 1) throw new Error(`mapAsync is invalid for ${this.label}`);
    this.mapped = true;
  }

  destroy(): void {
    this.destroyed = true;
    this.#device.liveBuffers.delete(this);
  }
}

export interface DispatchContext {
  readonly constants: Record<string, number> | undefined;
  readonly bindings: ReadonlyMap<number, MockBuffer>;
  readonly grid: readonly [number, number, number];
}

interface Command {
  readonly kind: 'dispatch' | 'copy';
  readonly run: () => void;
}

export class MockDevice {
  limits: GpuLimitsLike;
  readonly created: MockBuffer[] = [];
  readonly liveBuffers = new Set<MockBuffer>();
  readonly shaderCodes: string[] = [];
  readonly pipelines: { constants: Record<string, number> | undefined; layout: unknown; entryPoint: string }[] = [];
  readonly bindGroups: { binding: number; buffer: MockBuffer }[][] = [];
  readonly dispatches: DispatchContext[] = [];
  readonly scopeStack: { filter: Filter; errors: string[] }[] = [];
  compilationMessages: { type: string; message: string; lineNum: number; linePos: number }[] = [];
  /** Inject a WebGPU error at the next matching call */
  failAt: { readonly call: 'createBuffer' | 'createComputePipeline' | 'submit'; readonly filter: Filter; readonly message: string } | null = null;
  failMap: string | null = null;
  lostWith: string | null = null;
  destroyCount = 0;
  asyncPipelineCalls = 0;
  onDispatch: (context: DispatchContext) => void = defaultDispatch;

  readonly lost: Promise<{ reason: string; message: string }>;
  #resolveLost!: (info: { reason: string; message: string }) => void;

  constructor(limits: GpuLimitsLike = DEFAULT_LIMITS) {
    this.limits = limits;
    this.lost = new Promise((resolve) => {
      this.#resolveLost = resolve;
    });
  }

  /** Resolves device.lost; pending and later maps reject */
  lose(message = 'mock loss'): void {
    this.lostWith = message;
    this.#resolveLost({ reason: 'unknown', message });
  }

  #error(filter: Filter, message: string): void {
    for (let i = this.scopeStack.length - 1; i >= 0; i--) {
      if (this.scopeStack[i]!.filter === filter) {
        this.scopeStack[i]!.errors.push(message);
        return;
      }
    }
    throw new Error(`Uncaptured ${filter} error: ${message}`);
  }

  #inject(call: 'createBuffer' | 'createComputePipeline' | 'submit'): void {
    if (this.failAt?.call === call) {
      const { filter, message } = this.failAt;
      this.failAt = null;
      this.#error(filter, message);
    }
  }

  readonly queue = {
    writeBuffer: (buffer: MockBuffer, offset: number, data: Uint8Array) => {
      if ((buffer.usage & BUFFER_USAGE.COPY_DST) === 0 || buffer.destroyed) {
        this.#error('validation', `writeBuffer into ${buffer.label} without COPY_DST`);
        return;
      }
      buffer.writes.push('writeBuffer');
      buffer.data.set(data, offset);
    },
    submit: (commands: unknown[]) => {
      this.#inject('submit');
      for (const list of commands as Command[][]) for (const command of list) command.run();
    },
  };

  createBuffer(descriptor: { size: number; usage: number; mappedAtCreation?: boolean; label?: string }): MockBuffer {
    const buffer = new MockBuffer(this, descriptor.size, descriptor.usage, descriptor.mappedAtCreation === true, descriptor.label ?? '');
    if (descriptor.size % 4 !== 0 && descriptor.mappedAtCreation === true) this.#error('validation', 'mappedAtCreation size not a multiple of 4');
    this.created.push(buffer);
    this.liveBuffers.add(buffer);
    this.#inject('createBuffer');
    return buffer;
  }

  createShaderModule(descriptor: { code: string }) {
    this.shaderCodes.push(descriptor.code);
    const messages = this.compilationMessages;
    return { getCompilationInfo: async () => ({ messages }) };
  }

  createComputePipeline(descriptor: { layout: unknown; compute: { entryPoint: string; constants?: Record<string, number> } }) {
    this.pipelines.push({ constants: descriptor.compute.constants, layout: descriptor.layout, entryPoint: descriptor.compute.entryPoint });
    this.#inject('createComputePipeline');
    const constants = descriptor.compute.constants;
    return { constants, getBindGroupLayout: (index: number) => ({ index, constants }) };
  }

  async createComputePipelineAsync(): Promise<never> {
    this.asyncPipelineCalls++;
    throw new Error('createComputePipelineAsync must not be used (it crashes dawn.node 0.6.2)');
  }

  createBindGroup(descriptor: { layout: { constants?: Record<string, number> }; entries: { binding: number; resource: { buffer: MockBuffer } }[] }) {
    const entries = descriptor.entries.map((e) => ({ binding: e.binding, buffer: e.resource.buffer }));
    this.bindGroups.push(entries);
    return { entries, constants: descriptor.layout.constants };
  }

  createCommandEncoder() {
    const list: Command[] = [];
    let bindGroup: { entries: { binding: number; buffer: MockBuffer }[]; constants?: Record<string, number> } | null = null;
    return {
      beginComputePass: () => ({
        setPipeline: () => {},
        setBindGroup: (_index: number, group: typeof bindGroup) => {
          bindGroup = group;
        },
        dispatchWorkgroups: (x: number, y = 1, z = 1) => {
          const group = bindGroup!;
          list.push({
            kind: 'dispatch',
            run: () => {
              const context: DispatchContext = {
                constants: group.constants,
                bindings: new Map(group.entries.map((e) => [e.binding, e.buffer])),
                grid: [x, y, z],
              };
              this.dispatches.push(context);
              this.onDispatch(context);
            },
          });
        },
        end: () => {},
      }),
      copyBufferToBuffer: (source: MockBuffer, sourceOffset: number, destination: MockBuffer, destinationOffset: number, size: number) => {
        list.push({
          kind: 'copy',
          run: () => {
            if ((source.usage & BUFFER_USAGE.COPY_SRC) === 0 || (destination.usage & BUFFER_USAGE.COPY_DST) === 0) {
              this.#error('validation', `copy from ${source.label} to ${destination.label} breaks usage rules`);
              return;
            }
            destination.writes.push('copy');
            destination.data.set(source.data.subarray(sourceOffset, sourceOffset + size), destinationOffset);
          },
        });
      },
      finish: () => list,
    };
  }

  pushErrorScope(filter: Filter): void {
    this.scopeStack.push({ filter, errors: [] });
  }

  async popErrorScope(): Promise<{ message: string } | null> {
    const scope = this.scopeStack.pop();
    if (scope === undefined) throw new Error('popErrorScope with an empty stack');
    return scope.errors.length > 0 ? { message: scope.errors[0]! } : null;
  }

  destroy(): void {
    this.destroyCount++;
  }

  /** This mock as the structural device type */
  asDevice(): GpuDeviceLike {
    return this as unknown as GpuDeviceLike;
  }
}

/**
 * Writes result r = { status 0, localIndex r, edgeSlot requests[r], child 7, parentVisits 1000 + r, moveKey 42 } for each request,
 * so tests can check that results come back in request order across chunks; with DIAG it writes q = r, u = i, score = r + i
 */
export function defaultDispatch(context: DispatchContext): void {
  const requests = new DataView(context.bindings.get(3)!.data.buffer);
  const params = new DataView(context.bindings.get(4)!.data.buffer);
  const count = params.getUint32(8, true);
  const diagStride = params.getUint32(20, true);
  const out = new DataView(context.bindings.get(6)!.data.buffer);
  const diag = new DataView(context.bindings.get(5)!.data.buffer);
  for (let r = 0; r < count; r++) {
    const words = [0, r, requests.getUint32(4 * r, true), 7, 1000 + r, 42];
    words.forEach((w, k) => out.setUint32(32 * r + 4 * k, w, true));
    if (context.constants?.['DIAG'] === 1) {
      for (let i = 0; i < diagStride; i++) {
        const d = (r * diagStride + i) * 3 * 4;
        diag.setFloat32(d, r, true);
        diag.setFloat32(d + 4, i, true);
        diag.setFloat32(d + 8, r + i, true);
      }
    }
  }
}
