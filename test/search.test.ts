import { describe, expect, it } from 'vitest';

import { createCpuPmctsSearch } from '../src/gpu/pmcts-search.js';
import {
  ChessState,
  PMCTS_V4_TABLE1_PUCT,
  createBatchedPuctSearch,
  createSerialPuctSearch,
  type ExplorationSchedule,
  type Search,
  type SearchParams,
  type SearchResult,
} from '../src/index.js';
import { FIFTY_MOVE_FEN, FOOLS_MATE, MATE_IN_ONE_FEN, ONLY_MOVE_FEN, START, hashEvaluator, playAll, uniformEvaluator } from './helpers.js';

const PARAMS: SearchParams = {
  algorithm: 'puct',
  backend: 'cpu',
  nodes: 64,
  exploration: PMCTS_V4_TABLE1_PUCT,
  unvisitedValue: 0,
  moveTemperature: 0,
  seed: 565,
};

const SEARCHES: readonly [string, Search][] = [
  ['tree', createSerialPuctSearch()],
  ['batched', createBatchedPuctSearch(8)],
  ['pmcts', createCpuPmctsSearch()],
];

const MIDDLEGAME = playAll(START, ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'b5a4', 'g8f6']);

describe.each(SEARCHES)('%s search', (_name, search) => {
  it('spends the node budget and reports every legal root move', async () => {
    const result = await search(MIDDLEGAME.snapshot(), PARAMS, hashEvaluator(1));
    expect(result.stopReason).toBe('budget');
    expect(result.nodes).toBe(64);
    expect(result.children.map((c) => c.move).sort()).toEqual([...MIDDLEGAME.legalMoveIds()].sort());
    expect(MIDDLEGAME.legalMoveIds()).toContain(result.move);
  });

  it('finds mate in one', async () => {
    const result = await search(ChessState.fromFen(MATE_IN_ONE_FEN).snapshot(), { ...PARAMS, nodes: 200 }, uniformEvaluator);
    expect(result.move).toBe('f1f8');
  });

  it('plays the only legal move without searching', async () => {
    const result = await search(ChessState.fromFen(ONLY_MOVE_FEN).snapshot(), PARAMS, hashEvaluator(1));
    expect([result.move, result.nodes, result.stopReason]).toEqual(['a1b2', 0, 'only-move']);
  });

  it('stops when aborted', async () => {
    const result = await search(START.snapshot(), PARAMS, hashEvaluator(1), { signal: { aborted: true } });
    expect([result.nodes, result.stopReason]).toEqual([0, 'aborted']);
  });

  it('rejects a finished game', async () => {
    await expect(search(playAll(START, FOOLS_MATE).snapshot(), PARAMS, hashEvaluator(1))).rejects.toThrow();
  });
});

it('reports progress after every PUCT simulation', async () => {
  const seen: number[] = [];
  await createSerialPuctSearch()(START.snapshot(), { ...PARAMS, nodes: 5 }, hashEvaluator(1), { onProgress: (p) => seen.push(p.nodes) });
  expect(seen).toEqual([1, 2, 3, 4, 5]);
});

// Pins the root statistics of every search, so a refactor that changes search behaviour fails here
describe('behaviour snapshot', () => {
  const roots: readonly [string, ChessState][] = [
    ['start', START],
    ['middlegame', MIDDLEGAME],
    ['black mates in one', playAll(START, FOOLS_MATE.slice(0, 3))],
    ['white mates in one', ChessState.fromFen(MATE_IN_ONE_FEN)],
    ['fifty-move draw in one', ChessState.fromFen(FIFTY_MOVE_FEN)],
  ];
  const schedules: readonly [string, ExplorationSchedule][] = [
    ['dynamic', PMCTS_V4_TABLE1_PUCT],
    ['constant 1.5', { kind: 'constant', cPuct: 1.5 }],
  ];
  const round = (x: number) => Math.round(x * 1e9) / 1e9;
  const summary = (r: SearchResult) => ({
    move: r.move,
    nodes: r.nodes,
    rootWdl: r.rootWdl,
    visited: r.children.filter((c) => c.visits > 0).map((c) => `${c.move} ${c.visits} ${round(c.q)} ${round(c.prior)}`),
  });

  it.each([...SEARCHES, ['batched 3', createBatchedPuctSearch(3)] as [string, Search]])('%s', async (name, search) => {
    const out: Record<string, unknown> = {};
    for (const [rootName, root] of roots) {
      for (const [scheduleName, exploration] of name === 'pmcts' ? schedules.slice(0, 1) : schedules) {
        const result = await search(root.snapshot(), { ...PARAMS, nodes: 160, exploration }, hashEvaluator(7));
        out[`${rootName}, ${scheduleName}`] = summary(result);
      }
    }
    expect(out).toMatchSnapshot();
  });
});
