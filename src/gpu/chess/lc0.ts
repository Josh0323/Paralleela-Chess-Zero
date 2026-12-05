// Host side of lc0's input encoder and policy decoder on the GPU
// The policy table is built from LC0_POLICY_MOVES, which is copied from lc0 (GPL-3.0); see src/engine/lc0/policy-table.ts

import { positionFromFen } from '../../chess/mailbox/position.js';
import { STANDARD_START_FEN } from '../../chess/state.js';
import { LC0_INPUT_PLANES, LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { LC0_POLICY_MOVES } from '../../engine/lc0/policy-table.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import { compileKernels, createBuffer, f32Bits, readBuffer, upload, type GpuBufferLike, type GpuComputePipelineLike } from '../device.js';
import { MAX_MOVES, MOVE_LIST_WORDS, POSITION_WORDS, packPosition } from './layout.js';
import lc0Wgsl from './lc0.wgsl?raw';
import { RULES_BINDINGS, RULES_CONSTANTS, RULES_WGSL, pack, runKernel, type GpuChessRules } from './rules.js';

export const LC0_BINDINGS = Object.freeze({ planes: 7, logits: 8, policyTable: 9, priors: 10, targets: 11 });

// The start board's eight words, prepended as a const because an override cannot be an array
function startBoard(): string {
  const words = new Uint32Array(POSITION_WORDS);
  packPosition(positionFromFen(STANDARD_START_FEN), words, 0);
  return `const START_BOARD = array<u32, 8>(${Array.from(words.subarray(0, 8), (word) => `${word}u`).join(', ')});\n`;
}

/** lc0.wgsl after the rules kernels, whose functions it uses */
export const LC0_WGSL = startBoard() + RULES_WGSL + lc0Wgsl;
export const LC0_CONSTANTS: Readonly<Record<string, number>> = Object.freeze({
  ...RULES_CONSTANTS,
  PLANES: LC0_INPUT_PLANES,
  POLICY: LC0_POLICY_SIZE,
  PROMOTION_CODES: pack([0, 3, 0, 1, 2], 2),
});

const squareIndex = (name: string): number => (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);

/** (from · 64 + to) · 4 + promotion (none 0, q 1, r 2, b 3) → lc0 policy index, or −1; squares from the mover's side */
export function lc0PolicyTable(): Int32Array {
  const table = new Int32Array(64 * 64 * 4).fill(-1);
  LC0_POLICY_MOVES.forEach((move, index) => {
    const promotion = ' qrb'.indexOf(move.charAt(4) || ' ');
    table[(squareIndex(move.slice(0, 2)) * 64 + squareIndex(move.slice(2, 4))) * 4 + promotion] = index;
  });
  return table;
}

type Pipelines = Readonly<Record<'encode_planes' | 'policy_priors', GpuComputePipelineLike>>;

export class GpuLc0Codec {
  readonly rules: GpuChessRules;
  readonly #pipelines: Pipelines;
  readonly #table: GpuBufferLike;

  private constructor(rules: GpuChessRules, pipelines: Pipelines, table: GpuBufferLike) {
    this.rules = rules;
    this.#pipelines = pipelines;
    this.#table = table;
  }

  static async create(rules: GpuChessRules): Promise<GpuLc0Codec> {
    const pipelines = await compileKernels(rules.device, LC0_WGSL, 'pcz-lc0', ['encode_planes', 'policy_priors'], LC0_CONSTANTS);
    const table = lc0PolicyTable();
    return new GpuLc0Codec(rules, pipelines, upload(rules.device, new Uint32Array(table.buffer), 'pcz-lc0-policy-table'));
  }

  dispose(): void {
    this.#table.destroy();
  }

  /** Writes count × 112 × 64 floats, the network input for positions targets[0…count) */
  async encode(positions: GpuBufferLike, targets: GpuBufferLike, count: number, planes: GpuBufferLike): Promise<void> {
    await runKernel(this.rules.device, this.#pipelines.encode_planes, count * 8, [count, 0, 0, 0], [
      [RULES_BINDINGS.positions, positions],
      [LC0_BINDINGS.targets, targets],
      [LC0_BINDINGS.planes, planes],
    ]);
  }

  // logits holds count × 1858 network outputs in target order; priors gets count × MAX_MOVES floats, in each move list's order
  async priors(
    positions: GpuBufferLike,
    moves: GpuBufferLike,
    targets: GpuBufferLike,
    count: number,
    logits: GpuBufferLike,
    priors: GpuBufferLike,
    temperature = 1,
  ): Promise<void> {
    await runKernel(this.rules.device, this.#pipelines.policy_priors, count, [count, 1, MOVE_LIST_WORDS, f32Bits(temperature)], [
      [RULES_BINDINGS.positions, positions],
      [RULES_BINDINGS.moves, moves],
      [LC0_BINDINGS.targets, targets],
      [LC0_BINDINGS.logits, logits],
      [LC0_BINDINGS.policyTable, this.#table],
      [LC0_BINDINGS.priors, priors],
    ]);
  }

  /** For tests: planes and priors for packed positions, after legal_moves on all of them */
  async run(packed: Uint32Array, targets: Uint32Array, logits: Float32Array, temperature = 1): Promise<{ planes: Float32Array; priors: Float32Array }> {
    const rules = this.rules;
    const device = rules.device;
    const count = targets.length;
    const positionCount = packed.length / POSITION_WORDS;
    const owned = [
      upload(device, packed, 'pcz-lc0-positions'),
      createBuffer(device, positionCount * MOVE_LIST_WORDS * 4, 'pcz-lc0-moves'),
      upload(device, targets, 'pcz-lc0-targets'),
      upload(device, new Uint32Array(logits.buffer, logits.byteOffset, logits.length), 'pcz-lc0-logits'),
      createBuffer(device, count * LC0_INPUT_SIZE * 4, 'pcz-lc0-planes'),
      createBuffer(device, count * MAX_MOVES * 4, 'pcz-lc0-priors'),
    ] as const;
    const [positions, moves, targetBuffer, logitBuffer, planes, priors] = owned;
    try {
      await rules.legalMoves(positions, positionCount, moves);
      await this.encode(positions, targetBuffer, count, planes);
      await this.priors(positions, moves, targetBuffer, count, logitBuffer, priors, temperature);
      const planeWords = await readBuffer(device, planes, count * LC0_INPUT_SIZE);
      const priorWords = await readBuffer(device, priors, count * MAX_MOVES);
      return { planes: new Float32Array(planeWords.buffer), priors: new Float32Array(priorWords.buffer) };
    } finally {
      for (const buffer of owned) buffer.destroy();
    }
  }
}
