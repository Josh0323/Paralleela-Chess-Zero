/**
 * The app's post-search GPU selection check (app/engine/gpu-check.ts) on real hardware
 *
 * The worker runs it on every finished tree search when the network is on the GPU; here it runs on SerialMcts trees grown to the
 * app's largest budget, with the parameters app/game.ts sends, and every expanded node must come back OK
 */

import { describe, expect, it } from 'vitest';

import { ChessState, PMCTS_V4_TABLE1_PUCT } from '../../src/index.js';
import { checkGpuSelection, describeGpuCheck } from '../../app/engine/gpu-check.js';
import { hashEvaluator, searchTree } from '../helpers/gpu.js';
import { ADAPTER, useGpu } from './harness.js';

const gpu = useGpu();
const PUCT = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 } as const;

describe(`App GPU selection check on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it.each([1, 100, 800])('checks every expanded node of an %i-simulation tree', async (budget) => {
    const tree = await searchTree(ChessState.initial(), hashEvaluator(budget), budget, { puct: PUCT });
    const summary = await checkGpuSelection(gpu.ctx().selector, tree, PUCT);
    expect(summary.requests).toBeGreaterThanOrEqual(1);
    expect(summary.failed).toBe(0);
    expect(summary.matches + summary.mismatches).toBe(summary.requests);
    // Real search trees produced zero near-ties in G5, so a mismatch here would need a look
    expect(summary.mismatches).toBe(0);
    expect(describeGpuCheck(summary)).toMatch(new RegExp(`^GPU selection check: ${summary.requests}/${summary.requests} nodes match the CPU · `));
  });
});
