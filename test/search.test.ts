import { describe, expect, it } from 'vitest';

import { createCpuPmctsSearch } from '../src/pmcts/search.js';
import {
  ChessState,
  MUZERO_EXPLORATION,
  policySearch,
  puctSearch,
  treeSearch,
  type Evaluator,
  type ExplorationSchedule,
  type Search,
  type SearchParams,
  type SearchResult,
} from '../src/index.js';
import { FIFTY_MOVE_FEN, FOOLS_MATE, MATE_IN_ONE_FEN, ONLY_MOVE_FEN, START, hashEvaluator, playAll, uniformEvaluator } from './helpers.js';

const PARAMS: SearchParams = { nodes: 64, exploration: MUZERO_EXPLORATION, unvisitedValue: 0, seed: 565 };

const SEARCHES: readonly [string, Search][] = [
  ['tree', (start, params, evaluator, options) => puctSearch(start, { ...params, batchSize: 1 }, evaluator, options)],
  ['batched', (start, params, evaluator, options) => puctSearch(start, { ...params, batchSize: 8 }, evaluator, options)],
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

  it('rejects priors that do not sum to 1', async () => {
    const unnormalized: Evaluator = {
      evaluate: async (states) => states.map((s) => ({ priors: new Map(s.legalMoveIds().map((m) => [m, 1])), wdl: { w: 1, d: 0, l: 0 } })),
      dispose: async () => {},
    };
    await expect(search(START.snapshot(), PARAMS, unnormalized)).rejects.toThrow(/sum to 1/);
  });
});

// A fake SearchTree whose step() takes a fixed, controllable amount of real time, so the generic
// treeSearch driver's time limit and onProgress throttling can be tested without depending on how
// fast any real search happens to run
function fakeSearch(totalSteps: number, stepDelayMs: number): Search {
  return treeSearch(async (root) => {
    const moves = root.legalMoveIds();
    let n = 0;
    return {
      get nodes() {
        return n;
      },
      get done() {
        return n >= totalSteps;
      },
      async step() {
        if (stepDelayMs > 0) await new Promise((resolve) => setTimeout(resolve, stepDelayMs));
        n++;
      },
      root: () => ({ wdl: null, children: moves.map((move, i) => ({ move, visits: i === 0 ? n : 0, q: 0, prior: i === 0 ? 1 : 0 })) }),
    };
  });
}

describe('treeSearch time limit and progress', () => {
  it('stops at the time limit before the node budget', async () => {
    const search = fakeSearch(1000, 5);
    const result = await search(START.snapshot(), { ...PARAMS, nodes: 1000, timeLimitMs: 20 }, hashEvaluator(1));
    expect(result.stopReason).toBe('time');
    expect(result.nodes).toBeGreaterThan(0);
    expect(result.nodes).toBeLessThan(1000);
  });

  it('reports growing progress while it keeps searching', async () => {
    const search = fakeSearch(25, 8);
    const progressNodes: number[] = [];
    const result = await search(START.snapshot(), { ...PARAMS, nodes: 25 }, hashEvaluator(1), { onProgress: (p) => progressNodes.push(p.nodes) });
    expect(result.stopReason).toBe('budget');
    expect(progressNodes.length).toBeGreaterThan(0);
    for (let i = 1; i < progressNodes.length; i++) expect(progressNodes[i]!).toBeGreaterThanOrEqual(progressNodes[i - 1]!);
    expect(progressNodes.at(-1)!).toBeLessThanOrEqual(result.nodes);
  });
});

it('policy search plays the highest prior and reports the raw policy', async () => {
  const result = await policySearch(MIDDLEGAME.snapshot(), PARAMS, hashEvaluator(1));
  const [evaluation] = await hashEvaluator(1).evaluate([MIDDLEGAME]);
  const best = Math.max(...evaluation!.priors.values());
  expect([result.nodes, result.stopReason, result.rootWdl]).toEqual([0, 'budget', evaluation!.wdl]);
  expect(result.children.map((c) => c.prior)).toEqual([...evaluation!.priors.values()].sort((a, b) => b - a));
  expect(evaluation!.priors.get(result.move)).toBe(best);
});

it('PMCTS draws its particles from the seed', async () => {
  const visits = async (seed: number) => (await createCpuPmctsSearch()(MIDDLEGAME.snapshot(), { ...PARAMS, seed }, hashEvaluator(1))).children.map((c) => c.visits);
  expect(await visits(1)).toEqual(await visits(1));
  expect(await visits(1)).not.toEqual(await visits(2));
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
    ['dynamic', MUZERO_EXPLORATION],
    ['constant 1.5', { kind: 'constant', cPuct: 1.5 }],
  ];
  const round = (x: number) => Math.round(x * 1e9) / 1e9;
  const summary = (r: SearchResult) => ({
    move: r.move,
    nodes: r.nodes,
    rootWdl: r.rootWdl,
    visited: r.children.filter((c) => c.visits > 0).map((c) => `${c.move} ${c.visits} ${round(c.q)} ${round(c.prior)}`),
  });

  const batched3: Search = (start, params, evaluator, options) => puctSearch(start, { ...params, batchSize: 3 }, evaluator, options);
  it.each([...SEARCHES, ['batched 3', batched3] as [string, Search]])('%s', async (name, search) => {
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
