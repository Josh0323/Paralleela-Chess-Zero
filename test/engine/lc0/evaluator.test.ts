import { describe, expect, it } from 'vitest';

import {
  ChessState,
  LC0_INPUT_SIZE,
  LC0_POLICY_SIZE,
  Lc0Error,
  Lc0Evaluator,
  type Lc0ErrorCode,
  type Lc0Network,
  createOrtNetwork,
  encodeClassical112,
  lc0PolicyIndex,
  parseLc0Options,
  positionFens,
} from '../../../src/index.js';

/** Network whose logit for policy index i is logitOf(i), with a fixed WDL; records each call */
function fakeNetwork(logitOf: (index: number) => number, wdl: readonly number[] = [0.5, 0.3, 0.2]) {
  const calls: { planes: Float32Array; batch: number }[] = [];
  const network: Lc0Network = {
    async run(planes, batch) {
      calls.push({ planes: planes.slice(), batch });
      const policy = new Float32Array(batch * LC0_POLICY_SIZE).map((_, i) => logitOf(i % LC0_POLICY_SIZE));
      return { policy, wdl: new Float32Array(Array.from({ length: batch }, () => wdl).flat()) };
    },
  };
  return { network, calls };
}

async function expectLc0Error(action: () => Promise<unknown> | unknown, code: Lc0ErrorCode): Promise<void> {
  try {
    await action();
  } catch (error) {
    expect(error).toBeInstanceOf(Lc0Error);
    expect((error as Lc0Error).code).toBe(code);
    return;
  }
  throw new Error(`expected Lc0Error ${code}`);
}

const castling = ChessState.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');

describe('Lc0Evaluator', () => {
  it('returns priors over exactly the legal moves that sum to 1, with the network WDL', async () => {
    const { network } = fakeNetwork((i) => Math.sin(i));
    const [evaluation] = await new Lc0Evaluator(network).evaluate([castling]);
    expect([...evaluation!.priors.keys()].sort()).toEqual([...castling.legalMoveIds()].sort());
    const total = [...evaluation!.priors.values()].reduce((sum, p) => sum + p, 0);
    expect(total).toBeCloseTo(1, 12);
    expect(evaluation!.wdl.w).toBeCloseTo(0.5, 6);
    expect(evaluation!.wdl.d).toBeCloseTo(0.3, 6);
    expect(evaluation!.wdl.l).toBeCloseTo(0.2, 6);
  });

  it('reads each move from its own policy index, so castling uses the king-takes-rook logit', async () => {
    const castleIndex = lc0PolicyIndex(castling.findLegalMove('e1g1')!, 'w');
    const { network } = fakeNetwork((i) => (i === castleIndex ? 10 : 0));
    const [evaluation] = await new Lc0Evaluator(network).evaluate([castling]);
    const best = [...evaluation!.priors.entries()].sort((a, b) => b[1] - a[1])[0]!;
    expect(best[0]).toBe('e1g1');
  });

  it('flattens the priors as the temperature rises without changing their order', async () => {
    const { network } = fakeNetwork((i) => Math.sin(i) * 3);
    const evaluate = async (policyTemperature: number) =>
      (await new Lc0Evaluator(network, { inputFormat: 'classical-112', policyTemperature }).evaluate([castling]))[0]!.priors;
    const sharp = await evaluate(1);
    const flat = await evaluate(2);
    const order = (priors: ReadonlyMap<string, number>) => [...priors.entries()].sort((a, b) => b[1] - a[1]).map(([id]) => id);
    expect(order(flat)).toEqual(order(sharp));
    expect(Math.max(...flat.values())).toBeLessThan(Math.max(...sharp.values()));
  });

  it('evaluates a batch with one network call and keeps positions in order', async () => {
    const { network, calls } = fakeNetwork(() => 0);
    const states = [ChessState.initial(), ChessState.initial().play('e2e4')];
    const evaluations = await new Lc0Evaluator(network).evaluate(states);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.batch).toBe(2);
    expect(calls[0]!.planes.subarray(LC0_INPUT_SIZE)).toEqual(encodeClassical112(positionFens(states[1]!)));
    expect(evaluations.map((evaluation) => evaluation.priors.size)).toEqual([20, 20]);
  });

  it('skips the network for an empty batch and gives a mated side no priors', async () => {
    const { network, calls } = fakeNetwork(() => 0);
    const evaluator = new Lc0Evaluator(network);
    expect(await evaluator.evaluate([])).toEqual([]);
    expect(calls).toHaveLength(0);
    const mated = ChessState.initial().play('f2f3').play('e7e5').play('g2g4').play('d8h4');
    const [evaluation] = await evaluator.evaluate([mated]);
    expect(evaluation!.priors.size).toBe(0);
  });

  it('rejects non-finite network output', async () => {
    await expectLc0Error(() => new Lc0Evaluator(fakeNetwork(() => NaN).network).evaluate([castling]), 'invalid-network-output');
    await expectLc0Error(() => new Lc0Evaluator(fakeNetwork(() => 0, [NaN, 0, 1]).network).evaluate([castling]), 'invalid-network-output');
  });
});

describe('parseLc0Options', () => {
  it('fills in defaults and rejects unsupported formats and bad temperatures', async () => {
    expect(parseLc0Options(undefined)).toEqual({ inputFormat: 'classical-112', policyTemperature: 1 });
    expect(parseLc0Options({ policyTemperature: 1.359 }).policyTemperature).toBe(1.359);
    await expectLc0Error(() => parseLc0Options({ inputFormat: 'canonical-hectoplies' }), 'unsupported-input-format');
    await expectLc0Error(() => parseLc0Options({ policyTemperature: 0 }), 'invalid-option');
    await expectLc0Error(() => parseLc0Options({ policyTemperature: '1' }), 'invalid-option');
  });
});

describe('createOrtNetwork', () => {
  it('rejects a session without policy and WDL outputs', async () => {
    const session = { inputNames: ['/input/planes'], outputNames: ['/output/value'], run: async () => ({}) };
    await expectLc0Error(() => createOrtNetwork(session, class {}), 'invalid-network-output');
  });
});
