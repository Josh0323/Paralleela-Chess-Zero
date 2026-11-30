// Host side of the WGSL chess rules: compiles the kernels once and dispatches them on caller-owned buffers
// Pipelines are created synchronously because createComputePipelineAsync crashes dawn.node 0.6.2

import {
  BUFFER_USAGE,
  MAP_MODE_READ,
  maxStorageBytes,
  withErrorScopes,
  type GpuBufferLike,
  type GpuComputePipelineLike,
  type GpuDeviceLike,
} from '../device.js';
import { GpuSelectionError } from '../errors.js';
import { MOVE_LIST_WORDS, POSITION_WORDS } from './layout.js';
import { RULES_BINDINGS, RULES_WGSL, RULES_WORKGROUP_SIZE } from './rules.wgsl.js';

const MAX_WORKGROUPS = 65535;
export const STORAGE_USAGE = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST;

type Pipelines = Readonly<Record<'legal_moves' | 'expand_all' | 'make_moves' | 'game_status', GpuComputePipelineLike>>;

// Compiles code once and creates one pipeline per entry point
export async function compileKernels<E extends string>(device: GpuDeviceLike, code: string, label: string, entryPoints: readonly E[]): Promise<Record<E, GpuComputePipelineLike>> {
  const module = await withErrorScopes(device, `${label} shader compilation`, () => device.createShaderModule({ code, label }));
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length > 0) {
    throw new GpuSelectionError('webgpu-error', `${label} failed to compile: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
  }
  const pipelines = {} as Record<E, GpuComputePipelineLike>;
  for (const entryPoint of entryPoints) {
    pipelines[entryPoint] = await withErrorScopes(device, `pipeline ${entryPoint}`, () =>
      device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint }, label: `${label}-${entryPoint}` }),
    );
  }
  return pipelines;
}

export class GpuChessRules {
  readonly device: GpuDeviceLike;
  readonly #pipelines: Pipelines;

  private constructor(device: GpuDeviceLike, pipelines: Pipelines) {
    this.device = device;
    this.#pipelines = pipelines;
  }

  // The device stays owned by the caller
  static async create(device: GpuDeviceLike): Promise<GpuChessRules> {
    return new GpuChessRules(device, await compileKernels(device, RULES_WGSL, 'pcz-chess', ['legal_moves', 'expand_all', 'make_moves', 'game_status']));
  }

  createBuffer(bytes: number, label: string, usage = STORAGE_USAGE): GpuBufferLike {
    // Zero-sized buffers cannot be bound, so empty inputs still get one word
    const size = Math.max(4, Math.ceil(bytes / 4) * 4);
    if (size > maxStorageBytes(this.device.limits)) {
      throw new GpuSelectionError('device-limits', `${label} needs ${size} bytes, above this device's storage buffer limit`);
    }
    return this.device.createBuffer({ size, usage, label });
  }

  upload(words: Uint32Array, label: string): GpuBufferLike {
    const buffer = this.createBuffer(words.byteLength, label);
    this.device.queue.writeBuffer(buffer, 0, new Uint8Array(words.buffer, words.byteOffset, words.byteLength));
    return buffer;
  }

  // Waits for every earlier submission that writes buffer
  async read(buffer: GpuBufferLike, words: number): Promise<Uint32Array> {
    const bytes = Math.max(4, words * 4);
    const staging = this.createBuffer(bytes, 'pcz-chess-staging', BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST);
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(MAP_MODE_READ, 0, bytes);
      const copy = new Uint32Array(staging.getMappedRange(0, bytes).slice(0), 0, words);
      staging.unmap();
      return copy;
    } finally {
      staging.destroy();
    }
  }

  /** Writes [count, flags, keys…] per position at stride words; keys are written only when stride is MOVE_LIST_WORDS */
  async legalMoves(positions: GpuBufferLike, count: number, moves: GpuBufferLike, stride: number = MOVE_LIST_WORDS): Promise<void> {
    await this.dispatch(this.#pipelines.legal_moves, count, [count, stride === MOVE_LIST_WORDS ? 1 : 0, stride, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
    ]);
  }

  /** Writes every legal child of position p at offsets[p] onward, from move lists written with keys */
  async expandAll(positions: GpuBufferLike, count: number, moves: GpuBufferLike, offsets: GpuBufferLike, children: GpuBufferLike): Promise<void> {
    await this.dispatch(this.#pipelines.expand_all, count, [count, 1, MOVE_LIST_WORDS, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
      [RULES_BINDINGS.offsets, offsets],
      [RULES_BINDINGS.children, children],
    ]);
  }

  /** requests holds (parent index, move key) pairs; child i is written at i · POSITION_WORDS with its parent recorded */
  async makeMoves(positions: GpuBufferLike, requests: GpuBufferLike, count: number, children: GpuBufferLike): Promise<void> {
    await this.dispatch(this.#pipelines.make_moves, count, [count, 0, 0, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.requests, requests],
      [RULES_BINDINGS.children, children],
    ]);
  }

  /** One status word per position (see STATUS), from move lists of the same positions; parent links index positions */
  async gameStatus(positions: GpuBufferLike, count: number, moves: GpuBufferLike, statuses: GpuBufferLike): Promise<void> {
    await this.dispatch(this.#pipelines.game_status, count, [count, 1, MOVE_LIST_WORDS, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
      [RULES_BINDINGS.statuses, statuses],
    ]);
  }

  /** Move lists for packed positions, with keys */
  async moveLists(packed: Uint32Array): Promise<Uint32Array> {
    const count = packed.length / POSITION_WORDS;
    const positions = this.upload(packed, 'pcz-chess-positions');
    const moves = this.createBuffer(count * MOVE_LIST_WORDS * 4, 'pcz-chess-moves');
    try {
      await this.legalMoves(positions, count, moves);
      return await this.read(moves, count * MOVE_LIST_WORDS);
    } finally {
      positions.destroy();
      moves.destroy();
    }
  }

  /** Child positions for (parent index, move key) pairs */
  async children(packed: Uint32Array, requests: Uint32Array): Promise<Uint32Array> {
    const count = requests.length / 2;
    const positions = this.upload(packed, 'pcz-chess-positions');
    const requestBuffer = this.upload(requests, 'pcz-chess-requests');
    const children = this.createBuffer(count * POSITION_WORDS * 4, 'pcz-chess-children');
    try {
      await this.makeMoves(positions, requestBuffer, count, children);
      return await this.read(children, count * POSITION_WORDS);
    } finally {
      positions.destroy();
      requestBuffer.destroy();
      children.destroy();
    }
  }

  // params is the kernel's four-word uniform; invocations are rounded up to whole workgroups
  async dispatch(pipeline: GpuComputePipelineLike, invocations: number, params: readonly number[], bindings: readonly [number, GpuBufferLike][]): Promise<void> {
    if (invocations === 0) return;
    const workgroups = Math.ceil(invocations / RULES_WORKGROUP_SIZE);
    if (workgroups > MAX_WORKGROUPS) {
      throw new GpuSelectionError('device-limits', `${invocations} invocations need ${workgroups} workgroups, above the ${MAX_WORKGROUPS} one dispatch allows`);
    }
    const paramBuffer = this.createBuffer(16, 'pcz-chess-params', BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
    this.device.queue.writeBuffer(paramBuffer, 0, new Uint8Array(Uint32Array.from(params).buffer));
    await withErrorScopes(this.device, 'chess dispatch', () => {
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: RULES_BINDINGS.params, resource: { buffer: paramBuffer } }, ...bindings.map(([binding, buffer]) => ({ binding, resource: { buffer } }))],
      });
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroups);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
    });
    // WebGPU keeps a destroyed buffer alive for work already submitted
    paramBuffer.destroy();
  }
}
