import { describe, expect, it } from 'vitest';
import {
  CONNECT4_INPUT_SIZE,
  CONNECT4_SHAPE,
  Connect4Evaluator,
  Connect4State,
  MUZERO_EXPLORATION,
  createOrtNetwork,
  encodeConnect4,
  puctSearch,
  type OrtSessionLike,
  type OrtTensorConstructor,
  type Search,
  type SearchParams,
} from '../src/index.js';
import { createCpuPmctsSearch } from '../src/pmcts/search.js';
import { uniformEvaluator } from './helpers.js';

function perft(state: Connect4State, depth: number): number {
  if (depth === 0) return 1;
  let count = 0;
  for (const move of state.legalMoveIds()) count += perft(state.play(move), depth - 1);
  return count;
}

describe('Connect4State', () => {
  it('counts move sequences to depth 7', () => {
    // Nothing ends before ply 7, but 7 of the 6-ply sequences fill a column and leave six moves
    expect([1, 2, 3, 4, 5, 6, 7].map((depth) => perft(Connect4State.initial(), depth))).toEqual([7, 49, 343, 2401, 16807, 117649, 823536]);
  });

  it('drops a disc to the lowest empty row of its column', () => {
    const state = Connect4State.fromMoves('44');
    expect([state.cell(3, 0), state.cell(3, 1), state.cell(3, 2)]).toEqual(['w', 'b', null]);
    expect([state.sideToMove, state.ply, state.history()]).toEqual(['w', 2, ['4', '4']]);
  });

  it('ends at four in a row in every direction', () => {
    const wins: readonly [string, string][] = [
      ['1212121', 'w'],
      ['1122334', 'w'],
      ['12234334544', 'w'],
      ['76654554344', 'w'],
      ['12121232', 'b'],
    ];
    for (const [moves, winner] of wins) {
      const state = Connect4State.fromMoves(moves);
      expect(state.status(), moves).toEqual({ kind: 'win', winner });
      expect(state.legalMoveIds(), moves).toEqual([]);
      expect(Connect4State.fromMoves(moves.slice(0, -1)).status(), moves).toEqual({ kind: 'ongoing' });
    }
  });

  it('draws on a full board without four in a row', () => {
    let state = Connect4State.initial();
    for (const move of '111111222222533333344444455555666667777776') {
      expect(state.status().kind).toBe('ongoing');
      state = state.play(move);
    }
    expect(state.status()).toEqual({ kind: 'draw' });
    expect(state.legalMoveIds()).toEqual([]);
  });

  it('rejects malformed moves, full columns and moves after the end', () => {
    expect(() => Connect4State.initial().play('8')).toThrow(/Malformed/);
    expect(() => Connect4State.fromMoves('1111111')).toThrow(/full/);
    expect(() => Connect4State.fromMoves('12121213')).toThrow(/over/);
  });
});

describe('the searches on Connect 4', () => {
  // White has three on the bottom row, and only column 4 completes it
  const root = Connect4State.fromMoves('112233');
  const params: SearchParams = { nodes: 200, exploration: MUZERO_EXPLORATION, unvisitedValue: 0, seed: 565 };
  const searches: readonly [string, Search, SearchParams][] = [
    ['PUCT', puctSearch, params],
    ['batched PUCT', puctSearch, { ...params, batchSize: 8 }],
    ['PMCTS', createCpuPmctsSearch(), params],
  ];
  for (const [name, search, p] of searches) {
    it(`${name} plays the winning move`, async () => {
      const result = await search(root, p, uniformEvaluator);
      expect([result.stopReason, result.move]).toEqual(['budget', '4']);
    });
  }
});

describe('Connect4Evaluator', () => {
  it('encodes the board from the side to move, as training/connect4.py does', () => {
    const planes = new Float32Array(CONNECT4_INPUT_SIZE);
    // The first player to move again: its disc at the bottom of column 4, the second player's above it
    encodeConnect4(Connect4State.fromMoves('44'), planes);
    expect([planes[3], planes[42 + 7 + 3], planes.reduce((a, b) => a + b)]).toEqual([1, 1, 2]);
    encodeConnect4(Connect4State.fromMoves('4'), planes);
    expect(Array.from(planes.subarray(42, 49))).toEqual([0, 0, 0, 1, 0, 0, 0]);
  });

  it('softmaxes the legal columns only and passes the WDL through', async () => {
    const evaluator = new Connect4Evaluator({
      async run(_planes, batch) {
        return { policy: new Float32Array(batch * 7).map((_, i) => i % 7), wdl: new Float32Array(batch * 3).fill(0.25).map((x, i) => (i % 3 === 1 ? 0.5 : x)) };
      },
    });
    const [evaluation] = await evaluator.evaluate([Connect4State.fromMoves('111111')]);
    const priors = evaluation!.priors;
    expect([...priors.keys()]).toEqual(['2', '3', '4', '5', '6', '7']);
    expect([...priors.values()].reduce((a, b) => a + b)).toBeCloseTo(1, 12);
    expect(priors.get('3')! / priors.get('2')!).toBeCloseTo(Math.E, 12);
    expect(evaluation!.wdl).toEqual({ w: 0.25, d: 0.5, l: 0.25 });
  });
});

interface NodeModules {
  existsSync(path: string): boolean;
  fileURLToPath(url: URL): string;
}
const fs = (await import('node:' + 'fs')) as NodeModules;
const { fileURLToPath } = (await import('node:' + 'url')) as NodeModules;
const MODEL_PATH = fileURLToPath(new URL('../app/public/models/connect4.onnx', import.meta.url));
const hasModel = fs.existsSync(MODEL_PATH);

// Trained with training/train.py and copied there; skipped without it, like the T1 tests
describe.skipIf(!hasModel)('the trained Connect 4 network', async () => {
  const ort = (await import('onnxruntime-' + 'node')) as { InferenceSession: { create(path: string): Promise<OrtSessionLike> }; Tensor: OrtTensorConstructor };
  const evaluator = hasModel ? new Connect4Evaluator(createOrtNetwork(await ort.InferenceSession.create(MODEL_PATH), ort.Tensor, CONNECT4_SHAPE)) : undefined;

  it('takes a win and blocks one', async () => {
    const params: SearchParams = { nodes: 200, exploration: MUZERO_EXPLORATION, unvisitedValue: 0, seed: 565 };
    for (const moves of ['112233', '1122336']) {
      const result = await puctSearch(Connect4State.fromMoves(moves), params, evaluator!);
      expect(result.move, moves).toBe('4');
    }
  });
});
