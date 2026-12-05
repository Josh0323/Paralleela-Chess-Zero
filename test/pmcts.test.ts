import { describe, expect, it } from 'vitest';

import { ChessState, type Evaluator } from '../src/index.js';
import { ParticleMcts } from '../src/pmcts/particle.js';
import { FOOLS_MATE, MATE_IN_ONE_FEN, START, hashEvaluator, playAll } from './helpers.js';

async function run(root: ChessState, evaluator: Evaluator, seed: number, iterations: number) {
  const search = await ParticleMcts.create(root, evaluator, { particles: 16, iterations, seed });
  for (let i = 0; i < iterations; i++) await search.runIteration();
  return search.rootOutput();
}

describe('ParticleMcts', () => {
  it('finds mate in one, with q = +1 for the mating move', async () => {
    const out = await run(ChessState.fromFen(MATE_IN_ONE_FEN), hashEvaluator(11), 565, 12);
    expect(out.move).toBe('f1f8');
    expect(out.children.find((c) => c.move === 'f1f8')!.q).toBe(1);
  });

  it('is deterministic for a seed', async () => {
    const a = await run(START, hashEvaluator(5), 42, 6);
    expect(await run(START, hashEvaluator(5), 42, 6)).toEqual(a);
    expect(await run(START, hashEvaluator(5), 43, 6)).not.toEqual(a);
  });

  it('rejects a finished game', async () => {
    await expect(ParticleMcts.create(playAll(START, FOOLS_MATE), hashEvaluator(1), { particles: 16, iterations: 1, seed: 1 })).rejects.toThrow();
  });

  it('stays usable after a failed evaluation', async () => {
    const inner = hashEvaluator(3);
    let fail = false;
    const flaky: Evaluator<ChessState> = {
      evaluate: (states) => (fail ? Promise.reject(new Error('network down')) : inner.evaluate(states)),
      dispose: () => inner.dispose(),
    };
    const search = await ParticleMcts.create(START, flaky, { particles: 16, iterations: 3, seed: 9 });
    await search.runIteration();
    const before = search.rootOutput();
    fail = true;
    await expect(search.runIteration()).rejects.toThrow('network down');
    expect(search.rootOutput()).toEqual(before);
    fail = false;
    await search.runIteration();
    expect(search.rootOutput()).not.toEqual(before);
  });
});
