/**
 * The package entry point exports the Stage 2 search, and that search is a contract-compatible drop-in for createRandomMover
 *
 * The export surface must add the MCTS without dropping or shadowing any earlier export, and without leaking internals
 * The drop-in check calls both searches exactly as app/engine/worker.ts does, with the parameters app/game.ts sends
 */

import { describe, expect, it } from 'vitest';

import * as pkg from '../../src/index.js';
import {
  ChessState,
  PMCTS_V4_TABLE1_PUCT,
  UniformEvaluator,
  createRandomMover,
  createSerialPuctSearch,
  type Evaluator,
  type Search,
  type SearchParams,
  type SearchResult,
} from '../../src/index.js';
import * as mcts from '../../src/mcts/index.js';

// Compile-time checks: the adapter has the contract's Search type, and the contract Evaluator is what the search consumes
const asSearch: Search = createSerialPuctSearch();
const asEvaluator: Evaluator = new UniformEvaluator();
void pkg.SerialMcts.create(ChessState.initial(), asEvaluator, { puct: { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 } });

/** The parameters app/game.ts searchParams sends, at the default of 100 nodes */
const uiParams = (seed: number): SearchParams => ({
  algorithm: 'puct',
  backend: 'cpu',
  nodes: 100,
  exploration: PMCTS_V4_TABLE1_PUCT,
  unvisitedValue: 0,
  moveTemperature: 0,
  seed,
});

describe('package entry point', () => {
  it('exports the MCTS public surface, identical to src/mcts/index.js', () => {
    for (const name of ['createSerialPuctSearch', 'createBatchedPuctSearch', 'SerialMcts', 'BatchedMcts', 'MctsError', 'assertTreeInvariants'] as const) {
      expect(typeof pkg[name], name).toBe('function');
      expect(pkg[name], name).toBe(mcts[name]);
    }
    expect(Object.keys(mcts).sort()).toEqual(['BatchedMcts', 'MctsError', 'SerialMcts', 'assertTreeInvariants', 'createBatchedPuctSearch', 'createSerialPuctSearch']);
  });

  it('keeps every earlier export from the chess, search and engine layers', () => {
    const earlier = [
      'ChessState', 'ChessAdapterError', 'toMoveId', 'compareMoveIds', 'opponent', 'DRAW_REASON_FIDE',
      'SearchError', 'selectPuctAction', 'scorePuctEdges', 'backupPath', 'terminalValue', 'valueForPlayer',
      'initialEdgeStats', 'createEdgeStats', 'meanActionValue', 'validatePriorDistribution', 'normalizePriors', 'PMCTS_V4_TABLE1_PUCT',
      'createRandomMover', 'UniformEvaluator', 'createRng', 'hash32',
    ];
    for (const name of earlier) expect(name in pkg, name).toBe(true);
  });

  it('does not export MCTS internals', () => {
    for (const name of ['checkTree', 'treeAccess', 'frozenCopy', 'prepareNode', 'readEvaluation', 'wdlValue']) {
      expect(name in pkg, name).toBe(false);
    }
  });
});

describe('contract compatibility: a drop-in for createRandomMover', () => {
  // The guarantees test/engine/stubs.test.ts requires of the stub, plus the UI's reliance on legal, sorted, cloneable results
  function expectSameContract(result: SearchResult, root: ChessState, nodes: number): void {
    expect(root.legalMoveIds()).toContain(result.move);
    expect(result.children).toHaveLength(root.legalMoveIds().length);
    expect(result.nodes).toBe(nodes);
    const visits = result.children.map((child) => child.visits);
    expect(visits.reduce((sum, v) => sum + v, 0)).toBe(nodes);
    expect(visits).toEqual([...visits].sort((a, b) => b - a));
    expect(result.move).toBe(result.children[0]!.move);
    expect(result.stopReason).toBe('budget');
    expect(structuredClone(result)).toEqual(result);
  }

  it('returns a result with the same shape and guarantees as the stub, called the way the worker calls it', async () => {
    const root = ChessState.initial();
    const searches: [string, Search][] = [
      ['createRandomMover', createRandomMover()],
      ['createSerialPuctSearch', asSearch],
    ];
    const results: SearchResult[] = [];
    for (const [name, search] of searches) {
      const flag = { aborted: false };
      const result = await search(root.snapshot(), uiParams(7), new UniformEvaluator(), { signal: flag, yieldNow: async () => {} });
      expectSameContract(result, root, 100);
      for (const child of result.children) expect(Object.keys(child).sort(), name).toEqual(['move', 'prior', 'q', 'visits']);
      results.push(result);
    }
    expect(Object.keys(results[1]!).sort()).toEqual(Object.keys(results[0]!).sort());
  });

  it('continues a game from a snapshot with history, as the controller sends it, and differs from the stub only in being seed-independent', async () => {
    const root = ChessState.initial().play('e2e4').play('e7e5').play('g1f3');
    const first = await asSearch(root.snapshot(), uiParams(1), new UniformEvaluator());
    const second = await asSearch(root.snapshot(), uiParams(2), new UniformEvaluator());
    expectSameContract(first, root, 100);
    expect(second).toEqual(first);
  });
});
