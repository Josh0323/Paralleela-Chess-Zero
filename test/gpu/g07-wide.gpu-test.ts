/**
 * G7 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3): wide nodes and the strided edge loop
 *
 * The real 218-move position grown by SerialMcts, and synthetic nodes of 257, 600 and 4096 edges whose winner sits at local index
 * 0, 255, 256 or the last index, decided either by prior at n = 0 or by Q after one visit. Every case must be EXACT
 * Negative control: M6 (edge offset) must produce at least one FAIL
 */

import { afterAll, describe, expect, it } from 'vitest';

import { ChessState, PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';
import type { MctsOptions } from '../../src/mcts/index.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { hashEvaluator, searchTree } from '../helpers/gpu.js';
import { ADAPTER, compareRun, expectAllExact, expectNoFailures, mutantSelector, run, useGpu, writeReport } from './harness.js';
import { MAX_MOVES_FEN, wideNode } from './trees.js';

const gpu = useGpu();
const stats = new EquivalenceStats();
afterAll(() => writeReport('g07', { stats: stats.toJSON() }));

const TABLE1: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

describe(`G7 wide nodes on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('the real 218-move position: 218 root edges, every expanded node, all EXACT', async () => {
    const mcts: MctsOptions = { puct: TABLE1 };
    const view = await searchTree(ChessState.fromFen(MAX_MOVES_FEN), hashEvaluator(218), 300, mcts);
    expect(view.edges).toHaveLength(218);
    const tree = serializeTree(view);
    const local = new EquivalenceStats();
    for (const options of [TABLE1, { exploration: { kind: 'constant' as const, cPuct: 1 }, unvisitedValue: 0 }]) {
      compareRun(tree, await run(gpu.ctx(), tree, options, { diagnostics: true }), local);
    }
    stats.merge(local);
    expectAllExact(local, '218-move position');
  });

  const CASES = [257, 600, 4096].flatMap((width) =>
    [0, 255, 256, width - 1].flatMap((winner) => [false, true].map((byQ) => ({ width, winner, byQ }))),
  );

  it.each(CASES)('width $width, winner at $winner, decided by Q: $byQ', async ({ width, winner, byQ }) => {
    const tree = wideNode(width, winner, byQ);
    const local = new EquivalenceStats();
    const [c] = compareRun(tree, await run(gpu.ctx(), tree, TABLE1, { nodes: [0], diagnostics: true }), local);
    stats.merge(local);
    expectNoFailures(local, `width ${width}`);
    expect([c!.classification, c!.gpuIndex]).toEqual(['EXACT', winner]);
  });

  it('negative control M6 produces at least one FAIL', async () => {
    const selector = await mutantSelector(gpu.ctx().device, 'M6');
    const local = new EquivalenceStats();
    for (const width of [257, 600]) {
      const tree = wideNode(width, 256, false);
      compareRun(tree, await run(gpu.ctx(), tree, TABLE1, { nodes: [0], selector }), local);
    }
    selector.dispose();
    expect(local.counts.FAIL).toBeGreaterThan(0);
  });
});
