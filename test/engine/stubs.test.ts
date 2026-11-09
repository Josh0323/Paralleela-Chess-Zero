import { describe, expect, it } from 'vitest';

import {
  ChessState,
  PMCTS_V4_TABLE1_PUCT,
  UniformEvaluator,
  createRandomMover,
  createRng,
  type SearchParams,
} from '../../src/index.js';

const params = (seed: number): SearchParams => ({
  algorithm: 'puct',
  backend: 'cpu',
  nodes: 1,
  exploration: PMCTS_V4_TABLE1_PUCT,
  unvisitedValue: 0,
  moveTemperature: 0,
  seed,
});

const start = ChessState.initial();

describe('createRng', () => {
  it('is deterministic per seed and returns 24-bit floats in [0, 1)', () => {
    const a = createRng(7);
    const b = createRng(7);
    for (let i = 0; i < 1000; i++) {
      const x = a();
      expect(x).toBe(b());
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
      expect(Number.isInteger(x * 2 ** 24)).toBe(true);
    }
  });

  it('gives different streams for different seeds', () => {
    expect(createRng(1)()).not.toBe(createRng(2)());
  });
});

describe('UniformEvaluator', () => {
  it('spreads priors uniformly over exactly the legal moves', async () => {
    const state = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
    const [evaluation] = await new UniformEvaluator().evaluate([state]);
    const legal = state.legalMoveIds();
    expect([...evaluation!.priors.keys()].sort()).toEqual([...legal].sort());
    const total = [...evaluation!.priors.values()].reduce((sum, p) => sum + p, 0);
    expect(total).toBeCloseTo(1, 12);
    const { w, d, l } = evaluation!.wdl;
    expect(w + d + l).toBe(1);
    expect(w - l).toBe(0);
  });
});

describe('createRandomMover', () => {
  const evaluator = new UniformEvaluator();

  it('plays a legal move and is reproducible for a seed', async () => {
    const search = createRandomMover();
    const first = await search(start.snapshot(), params(42), evaluator);
    const again = await search(start.snapshot(), params(42), evaluator);
    expect(start.legalMoveIds()).toContain(first.move);
    expect(again.move).toBe(first.move);
    expect(first.children).toHaveLength(20);
  });

  it('returns visits that sum to the node budget, sorted, with the played move first', async () => {
    const result = await createRandomMover()(start.snapshot(), { ...params(5), nodes: 200 }, evaluator);
    const visits = result.children.map((child) => child.visits);
    expect(result.nodes).toBe(200);
    expect(visits.reduce((sum, v) => sum + v, 0)).toBe(200);
    expect(visits).toEqual([...visits].sort((a, b) => b - a));
    expect(result.move).toBe(result.children[0]!.move);
  });

  it('varies the move across seeds', async () => {
    const search = createRandomMover();
    const moves = new Set<string>();
    for (let seed = 0; seed < 20; seed++) {
      moves.add((await search(start.snapshot(), params(seed), evaluator)).move);
    }
    expect(moves.size).toBeGreaterThan(1);
  });

  it('stops early when aborted', async () => {
    const search = createRandomMover({ thinkMs: 10_000 });
    const begin = Date.now();
    const result = await search(start.snapshot(), params(1), evaluator, { signal: { aborted: true } });
    expect(result.stopReason).toBe('aborted');
    expect(Date.now() - begin).toBeLessThan(1000);
  });

  it('reports only-move when there is one legal move', async () => {
    const state = ChessState.fromFen('k7/8/8/8/8/8/1r6/K7 w - - 0 1');
    expect(state.legalMoveIds()).toHaveLength(1);
    const result = await createRandomMover()(state.snapshot(), params(3), evaluator);
    expect(result.stopReason).toBe('only-move');
  });

  it('rejects in throw mode', async () => {
    await expect(createRandomMover({ misbehave: 'throw' })(start.snapshot(), params(1), evaluator)).rejects.toThrow();
  });
});
