// Game status, lc0 input planes and policy priors on the GPU against ChessState and Lc0Evaluator, on games stored as
// parent-linked chains full of repetitions, fifty-move counts and en passant
// Run: PCZ_GPU_ADAPTER="<dawn adapter name>" PCZ_GPU_BACKEND=<d3d12|vulkan|metal> npx vitest run --config vitest.gpu.config.ts test/gpu/chess-lc0.gpu-test.ts

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { makeMove, moveKey } from '../../src/chess/mailbox/movegen.js';
import { positionFromFen } from '../../src/chess/mailbox/position.js';
import type { AcquiredDevice } from '../../src/gpu/device.js';
import { MAX_MOVES, MOVE_LIST_WORDS, NONE, POSITION_WORDS, packPosition } from '../../src/gpu/chess/layout.js';
import { GpuLc0Codec } from '../../src/gpu/chess/lc0.js';
import { GpuChessRules } from '../../src/gpu/chess/rules.js';
import { STATUS } from '../../src/gpu/chess/rules.wgsl.js';
import {
  ChessState,
  LC0_INPUT_SIZE,
  LC0_POLICY_SIZE,
  Lc0Evaluator,
  createRng,
  encodeClassical112,
  lc0HistoryFens,
  parseLc0Options,
  type GameStatus,
  type Lc0Network,
  type MoveId,
} from '../../src/index.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';
import { acquire, loadDawn } from './harness.js';

let acquired: AcquiredDevice | null = null;
let codec: GpuLc0Codec | null = null;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    acquired = await acquire(await loadDawn());
    codec = await GpuLc0Codec.create(await GpuChessRules.create(acquired.device));
  } catch (error) {
    setupError = error;
  }
});
afterAll(() => {
  codec?.dispose();
  acquired?.device.destroy();
});

function gpu(): GpuLc0Codec {
  if (setupError !== null) throw setupError;
  if (codec === null) throw new Error('GPU codec is not ready');
  return codec;
}

const PROMOTION_TYPE: Record<string, number> = { n: 2, b: 3, r: 4, q: 5 };
const squareOf = (name: string): number => (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);
const keyOf = (id: MoveId): number => moveKey(squareOf(id.slice(0, 2)), squareOf(id.slice(2, 4)), PROMOTION_TYPE[id.charAt(4)] ?? 0);

const STARTS = [
  ...PERFT_POSITIONS.map((p) => p.fen),
  '4k3/8/8/8/8/8/8/R3K2R w KQ - 80 60',
  // e3 is capturable at the start, so padded history takes back e2e4
  'rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3',
  // After d2d4 the e4 pawn is pinned: chess.js hashes the en passant square, the FEN and lc0 leave it out
  '1n2k3/8/8/8/4p3/8/3P4/1N2R2K w - - 0 1',
];

interface Corpus {
  readonly states: ChessState[];
  readonly packed: Uint32Array;
}

// Repetition-heavy random games: half the time a side undoes its previous quiet piece move
function corpus(): Corpus {
  const rng = createRng(2026);
  const states: ChessState[] = [];
  const words: number[] = [];
  const record = new Uint32Array(POSITION_WORDS);
  for (const fen of STARTS) {
    for (let game = 0; game < 3; game++) {
      let state = ChessState.fromFen(fen);
      let position = positionFromFen(state.startFen);
      let parent = NONE;
      let move = NONE;
      for (let ply = 0; ply < 90; ply++) {
        packPosition(position, record, 0, parent, move);
        parent = states.length;
        states.push(state);
        words.push(...record);
        const legal = state.legalMoves();
        if (legal.length === 0) break;
        const undo = state.history().at(-2);
        const reverse = undo === undefined ? undefined : state.findLegalMove(undo.slice(2, 4) + undo.slice(0, 2));
        const quiet = legal.filter((m) => m.piece !== 'p' && !m.isCapture);
        const r = rng();
        const id =
          r < 0.5 && reverse !== undefined && reverse.piece !== 'p' && !reverse.isCapture
            ? reverse.id
            : (r < 0.85 && quiet.length > 0 ? quiet : legal)[Math.floor(rng() * (r < 0.85 && quiet.length > 0 ? quiet : legal).length)]!.id;
        move = keyOf(id);
        state = state.play(id);
        position = makeMove(position, move);
      }
    }
  }
  return { states, packed: Uint32Array.from(words) };
}

function statusWord(status: GameStatus): number {
  if (status.kind === 'ongoing') return STATUS.ongoing;
  if (status.kind === 'checkmate') return STATUS.checkmate;
  const bits = { stalemate: STATUS.stalemate, 'insufficient-material': STATUS.insufficientMaterial, 'threefold-repetition': STATUS.threefold, 'fifty-move-rule': STATUS.fiftyMove };
  return status.reasons.reduce<number>((word, reason) => word | bits[reason], STATUS.draw);
}

describe('game_status', () => {
  it('matches ChessState.status() for every position, repetitions and fifty-move draws included', async () => {
    const { states, packed } = corpus();
    const rules = gpu().rules;
    const positions = rules.upload(packed, 'positions');
    const moves = rules.createBuffer(states.length * MOVE_LIST_WORDS * 4, 'moves');
    const statuses = rules.createBuffer(states.length * 4, 'statuses');
    try {
      await rules.legalMoves(positions, states.length, moves);
      await rules.gameStatus(positions, states.length, moves, statuses);
      const words = await rules.read(statuses, states.length);
      const expected = states.map((s) => statusWord(s.status()));
      const wrong = expected.flatMap((word, i) => (words[i] === word ? [] : [`${i} ${states[i]!.fen()}: gpu ${words[i]}, cpu ${word}`]));
      expect(wrong.slice(0, 5)).toEqual([]);
      expect(expected.filter((w) => w & STATUS.threefold).length).toBeGreaterThan(20);
      expect(expected.filter((w) => w & STATUS.fiftyMove).length).toBeGreaterThan(0);
    } finally {
      positions.destroy();
      moves.destroy();
      statuses.destroy();
    }
  });
});

describe('encode_planes and policy_priors', () => {
  for (const temperature of [1, 1.359]) {
    it(`match encodeClassical112 exactly and Lc0Evaluator's priors within 1e-5 (temperature ${temperature})`, async () => {
      const { states, packed } = corpus();
      const rng = createRng(temperature * 1000);
      const logits = Float32Array.from({ length: states.length * LC0_POLICY_SIZE }, () => rng() * 8 - 4);
      const targets = Uint32Array.from(states.keys());
      const { planes, priors } = await gpu().run(packed, targets, logits, temperature);

      const planeMismatches: string[] = [];
      states.forEach((state, b) => {
        const expected = encodeClassical112(lc0HistoryFens(state));
        const got = planes.subarray(b * LC0_INPUT_SIZE, (b + 1) * LC0_INPUT_SIZE);
        const at = expected.findIndex((v, i) => v !== got[i]);
        if (at !== -1) planeMismatches.push(`${b} ${state.fen()}: plane ${Math.floor(at / 64)} square ${at % 64}: gpu ${got[at]}, cpu ${expected[at]}`);
      });
      expect(planeMismatches.slice(0, 5)).toEqual([]);

      const network: Lc0Network = {
        async run(_planes, batch) {
          expect(batch).toBe(states.length);
          return { policy: logits, wdl: new Float32Array(batch * 3).fill(1 / 3) };
        },
      };
      const evaluations = await new Lc0Evaluator(network, parseLc0Options({ policyTemperature: temperature })).evaluate(states);
      let worst = 0;
      states.forEach((state, b) => {
        state.legalMoveIds().forEach((id, i) => {
          worst = Math.max(worst, Math.abs(priors[b * MAX_MOVES + i]! - evaluations[b]!.priors.get(id)!));
        });
      });
      expect(worst).toBeLessThan(1e-5);
    });
  }
});
