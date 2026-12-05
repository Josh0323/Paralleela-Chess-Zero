// Host side of the WGSL chess rules: compiles the kernels once and dispatches them on caller-owned buffers

import {
  BUFFER_USAGE,
  compileKernels,
  createBuffer,
  dispatch,
  readBuffer,
  upload,
  type GpuBufferLike,
  type GpuComputePipelineLike,
  type GpuDeviceLike,
} from '../device.js';
import { MOVE_LIST_WORDS, POSITION_WORDS } from './layout.js';
import { RULES_BINDINGS, RULES_WGSL, RULES_WORKGROUP_SIZE } from './rules.wgsl.js';

type Pipelines = Readonly<Record<'legal_moves' | 'expand_all' | 'make_moves' | 'game_status', GpuComputePipelineLike>>;

// For every kernel built on the rules prelude (chess, lc0 and PMCTS): params is its four-word uniform, and invocations are
// rounded up to whole workgroups
export async function runKernel(
  device: GpuDeviceLike,
  pipeline: GpuComputePipelineLike,
  invocations: number,
  params: readonly number[],
  bindings: readonly (readonly [number, GpuBufferLike])[],
): Promise<void> {
  if (invocations === 0) return;
  const paramBuffer = createBuffer(device, 16, 'pcz-params', BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
  device.queue.writeBuffer(paramBuffer, 0, new Uint8Array(Uint32Array.from(params).buffer));
  await dispatch(device, pipeline, Math.ceil(invocations / RULES_WORKGROUP_SIZE), [[RULES_BINDINGS.params, paramBuffer], ...bindings]);
  // WebGPU keeps a destroyed buffer alive for work already submitted
  paramBuffer.destroy();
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

  /** Writes [count, flags, keys…] per position at stride words; keys are written only when stride is MOVE_LIST_WORDS */
  async legalMoves(positions: GpuBufferLike, count: number, moves: GpuBufferLike, stride: number = MOVE_LIST_WORDS): Promise<void> {
    await runKernel(this.device, this.#pipelines.legal_moves, count, [count, stride === MOVE_LIST_WORDS ? 1 : 0, stride, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
    ]);
  }

  /** Writes every legal child of position p at offsets[p] onward, from move lists written with keys */
  async expandAll(positions: GpuBufferLike, count: number, moves: GpuBufferLike, offsets: GpuBufferLike, children: GpuBufferLike): Promise<void> {
    await runKernel(this.device, this.#pipelines.expand_all, count, [count, 1, MOVE_LIST_WORDS, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
      [RULES_BINDINGS.offsets, offsets],
      [RULES_BINDINGS.children, children],
    ]);
  }

  /** requests holds (parent index, move key) pairs; child i is written at i · POSITION_WORDS with its parent recorded */
  async makeMoves(positions: GpuBufferLike, requests: GpuBufferLike, count: number, children: GpuBufferLike): Promise<void> {
    await runKernel(this.device, this.#pipelines.make_moves, count, [count, 0, 0, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.requests, requests],
      [RULES_BINDINGS.children, children],
    ]);
  }

  /** One status word per position (see STATUS), from move lists of the same positions; parent links index positions */
  async gameStatus(positions: GpuBufferLike, count: number, moves: GpuBufferLike, statuses: GpuBufferLike): Promise<void> {
    await runKernel(this.device, this.#pipelines.game_status, count, [count, 1, MOVE_LIST_WORDS, 0], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
      [RULES_BINDINGS.statuses, statuses],
    ]);
  }

  /** Move lists for packed positions, with keys */
  async moveLists(packed: Uint32Array): Promise<Uint32Array> {
    const count = packed.length / POSITION_WORDS;
    const positions = upload(this.device, packed, 'pcz-chess-positions');
    const moves = createBuffer(this.device, count * MOVE_LIST_WORDS * 4, 'pcz-chess-moves');
    try {
      await this.legalMoves(positions, count, moves);
      return await readBuffer(this.device, moves, count * MOVE_LIST_WORDS);
    } finally {
      positions.destroy();
      moves.destroy();
    }
  }

  /** Child positions for (parent index, move key) pairs */
  async children(packed: Uint32Array, requests: Uint32Array): Promise<Uint32Array> {
    const count = requests.length / 2;
    const positions = upload(this.device, packed, 'pcz-chess-positions');
    const requestBuffer = upload(this.device, requests, 'pcz-chess-requests');
    const children = createBuffer(this.device, count * POSITION_WORDS * 4, 'pcz-chess-children');
    try {
      await this.makeMoves(positions, requestBuffer, count, children);
      return await readBuffer(this.device, children, count * POSITION_WORDS);
    } finally {
      positions.destroy();
      requestBuffer.destroy();
      children.destroy();
    }
  }
}
