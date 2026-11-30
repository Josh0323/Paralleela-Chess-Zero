/**
 * The app's 'gpu-batched' search (src/gpu/search.ts): the engine contract's Search over GpuBatchedMcts must give the same
 * SearchResult as createBatchedPuctSearch, through the same wrapper, for complete, aborted and only-move searches
 */

import { describe, expect, it } from 'vitest';

import { ChessState, PMCTS_V4_TABLE1_PUCT, createBatchedPuctSearch, type SearchParams } from '../../src/index.js';
import { createGpuBatchedPuctSearch } from '../../src/gpu/search.js';
import { DESCENT_ROOTS, recordingEvaluator } from '../helpers/descent-workloads.js';
import { useGpu } from './harness.js';

const gpu = useGpu();
const BATCH = 16;

function params(nodes: number): SearchParams {
  return { algorithm: 'puct', backend: 'cpu', nodes, exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0, moveTemperature: 0, seed: 1 };
}

describe('app gpu-batched search', () => {
  it('returns the same SearchResult as the CPU batched search, with the same evaluator calls', async () => {
    const search = createGpuBatchedPuctSearch(BATCH, gpu.ctx().device);
    for (const [name, root] of DESCENT_ROOTS) {
      if (root.status().kind !== 'ongoing' || root.legalMoveIds().length < 2) continue;
      const cpuEvaluator = recordingEvaluator();
      const gpuEvaluator = recordingEvaluator();
      const cpu = await createBatchedPuctSearch(BATCH)(root.snapshot(), params(200), cpuEvaluator);
      const result = await search(root.snapshot(), params(200), gpuEvaluator);
      expect(result, name).toEqual(cpu);
      expect(gpuEvaluator.calls, name).toEqual(cpuEvaluator.calls);
    }
  });

  it('stops at the batch boundary after an abort, like the CPU batched search', async () => {
    const root = ChessState.initial().snapshot();
    const abortAfter = (batches: number) => {
      const signal = { aborted: false };
      let seen = 0;
      return { signal, onProgress: () => void (++seen >= batches && (signal.aborted = true)) };
    };
    const cpu = await createBatchedPuctSearch(BATCH)(root, params(800), recordingEvaluator(), abortAfter(3));
    const result = await createGpuBatchedPuctSearch(BATCH, gpu.ctx().device)(root, params(800), recordingEvaluator(), abortAfter(3));
    expect(result.stopReason).toBe('aborted');
    expect(result.nodes).toBe(3 * BATCH);
    expect(result).toEqual(cpu);
  });

  it('answers a single legal move as only-move', async () => {
    const forced = ChessState.fromFen('k7/8/8/8/8/8/1q6/K7 w - - 0 1').snapshot();
    const result = await createGpuBatchedPuctSearch(BATCH, gpu.ctx().device)(forced, params(100), recordingEvaluator());
    expect(result.stopReason).toBe('only-move');
    expect(result.move).toBe('a1b2');
  });
});
