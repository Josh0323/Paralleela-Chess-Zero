// The WGSL chess rules against their TypeScript twin, src/chess/mailbox: move lists position by position,
// children word by word, and perft against CPW counts and deeper CPU perft
// Run: PCZ_GPU_ADAPTER="<dawn adapter name>" PCZ_GPU_BACKEND=<d3d12|vulkan|metal> npx vitest run --config vitest.gpu.config.ts test/gpu/chess-rules.gpu-test.ts

import { Chess } from 'chess.js';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { epCaptureLegal, inCheck, legalMoveKeys, makeMove, perft } from '../../src/chess/mailbox/movegen.js';
import { positionFromFen, type Position } from '../../src/chess/mailbox/position.js';
import type { AcquiredDevice } from '../../src/gpu/device.js';
import {
  MOVE_FLAG_EP_LEGAL,
  MOVE_FLAG_IN_CHECK,
  MOVE_LIST_WORDS,
  NONE,
  POSITION_WORDS,
  packPosition,
  packPositions,
} from '../../src/gpu/chess/layout.js';
import { gpuPerft } from '../../src/gpu/chess/perft.js';
import { GpuChessRules } from '../../src/gpu/chess/rules.js';
import { createRng } from '../../src/index.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';
import { acquire, loadDawn } from './harness.js';

let acquired: AcquiredDevice | null = null;
let rules: GpuChessRules | null = null;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    acquired = await acquire(await loadDawn());
    rules = await GpuChessRules.create(acquired.device);
  } catch (error) {
    setupError = error;
  }
});
afterAll(() => acquired?.device.destroy());

function gpu(): GpuChessRules {
  if (setupError !== null) throw setupError;
  if (rules === null) throw new Error('GPU chess rules are not ready');
  return rules;
}

const roots = (): Position[] => PERFT_POSITIONS.map((p) => positionFromFen(new Chess(p.fen).fen()));

// Random games from every perft root, plus every child of each root: castling, en passant, promotions and checks all occur
function corpus(): Position[] {
  const rng = createRng(565);
  const out: Position[] = [];
  for (const root of roots()) {
    for (const key of legalMoveKeys(root)) out.push(makeMove(root, key));
    for (let game = 0; game < 6; game++) {
      let position = root;
      for (let ply = 0; ply < 150; ply++) {
        out.push(position);
        const keys = legalMoveKeys(position);
        if (keys.length === 0) break;
        position = makeMove(position, keys[Math.floor(rng() * keys.length)]!);
      }
    }
  }
  return out;
}

describe('legal_moves', () => {
  it('matches the CPU move list and flags for every position in the corpus', async () => {
    const positions = corpus();
    const lists = await gpu().moveLists(packPositions(positions));
    const mismatches: string[] = [];
    positions.forEach((position, p) => {
      const base = p * MOVE_LIST_WORDS;
      const count = lists[base]!;
      const keys = Array.from(lists.subarray(base + 2, base + 2 + count));
      const expectedFlags = (inCheck(position) ? MOVE_FLAG_IN_CHECK : 0) | (epCaptureLegal(position) ? MOVE_FLAG_EP_LEGAL : 0);
      const expected = legalMoveKeys(position);
      if (keys.join() !== expected.join() || lists[base + 1] !== expectedFlags) mismatches.push(`position ${p}: gpu ${count} moves, cpu ${expected.length}`);
    });
    expect(positions.length).toBeGreaterThan(5000);
    expect(mismatches.slice(0, 10)).toEqual([]);
  });
});

describe('make_moves', () => {
  it('writes the same child as makeMove, word for word, for every legal move of a position sample', async () => {
    const positions = corpus().filter((_, i) => i % 7 === 0);
    const requests: number[] = [];
    const expected: number[] = [];
    const child = new Uint32Array(POSITION_WORDS);
    positions.forEach((position, p) => {
      for (const key of legalMoveKeys(position)) {
        requests.push(p, key);
        packPosition(makeMove(position, key), child, 0, p, key);
        expected.push(...child);
      }
    });
    const children = await gpu().children(packPositions(positions), Uint32Array.from(requests));
    const words = Array.from(children);
    const first = words.findIndex((w, i) => w !== expected[i]);
    expect(first === -1 ? null : `child ${Math.floor(first / POSITION_WORDS)} word ${first % POSITION_WORDS}`).toBeNull();
    expect(words.length).toBe(expected.length);
    expect(NONE).toBe(0xffffffff);
  });
});

describe('perft', () => {
  PERFT_POSITIONS.forEach((fixture, i) => {
    const counts = { ...Object.fromEntries(Object.entries(fixture.tallies).map(([d, t]) => [d, t.nodes])), ...fixture.nodes };
    it(`${fixture.name}: CPW counts at depths ${Object.keys(counts).join(', ')}`, async () => {
      for (const [depth, nodes] of Object.entries(counts)) {
        expect(await gpuPerft(gpu(), roots()[i]!, Number(depth)), `depth ${depth}`).toBe(nodes);
      }
    });
    it(`${fixture.name}: depth 4 equals CPU perft`, async () => {
      const root = roots()[i]!;
      expect(await gpuPerft(gpu(), root, 4)).toBe(perft(root, 4));
    });
  });
});
