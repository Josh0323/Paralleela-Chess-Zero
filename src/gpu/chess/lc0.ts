// Host side of lc0's input encoder and policy decoder on the GPU
// The policy table is built from LC0_POLICY_MOVES, which is copied from lc0 (GPL-3.0); see src/engine/lc0/policy-table.ts

import { LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { LC0_POLICY_MOVES } from '../../engine/lc0/policy-table.js';
import type { GpuBufferLike, GpuComputePipelineLike } from '../device.js';
import { MAX_MOVES, MOVE_LIST_WORDS, POSITION_WORDS } from './layout.js';
import { LC0_BINDINGS, LC0_WGSL } from './lc0.wgsl.js';
import { compileKernels, type GpuChessRules } from './rules.js';
import { RULES_BINDINGS } from './rules.wgsl.js';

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
    const pipelines = await compileKernels(rules.device, LC0_WGSL, 'pcz-lc0', ['encode_planes', 'policy_priors']);
    const table = lc0PolicyTable();
    return new GpuLc0Codec(rules, pipelines, rules.upload(new Uint32Array(table.buffer), 'pcz-lc0-policy-table'));
  }

  dispose(): void {
    this.#table.destroy();
  }

  /** Writes count × 112 × 64 floats, the network input for positions targets[0…count) */
  async encode(positions: GpuBufferLike, targets: GpuBufferLike, count: number, planes: GpuBufferLike): Promise<void> {
    await this.rules.dispatch(this.#pipelines.encode_planes, count * 8, [count, 0, 0, 0], [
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
    const temperatureBits = new Uint32Array(Float32Array.of(temperature).buffer)[0]!;
    await this.rules.dispatch(this.#pipelines.policy_priors, count, [count, 1, MOVE_LIST_WORDS, temperatureBits], [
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
    const count = targets.length;
    const positionCount = packed.length / POSITION_WORDS;
    const owned = [
      rules.upload(packed, 'pcz-lc0-positions'),
      rules.createBuffer(positionCount * MOVE_LIST_WORDS * 4, 'pcz-lc0-moves'),
      rules.upload(targets, 'pcz-lc0-targets'),
      rules.upload(new Uint32Array(logits.buffer, logits.byteOffset, logits.length), 'pcz-lc0-logits'),
      rules.createBuffer(count * LC0_INPUT_SIZE * 4, 'pcz-lc0-planes'),
      rules.createBuffer(count * MAX_MOVES * 4, 'pcz-lc0-priors'),
    ] as const;
    const [positions, moves, targetBuffer, logitBuffer, planes, priors] = owned;
    try {
      await rules.legalMoves(positions, positionCount, moves);
      await this.encode(positions, targetBuffer, count, planes);
      await this.priors(positions, moves, targetBuffer, count, logitBuffer, priors, temperature);
      const planeWords = await rules.read(planes, count * LC0_INPUT_SIZE);
      const priorWords = await rules.read(priors, count * MAX_MOVES);
      return { planes: new Float32Array(planeWords.buffer), priors: new Float32Array(priorWords.buffer) };
    } finally {
      for (const buffer of owned) buffer.destroy();
    }
  }
}
