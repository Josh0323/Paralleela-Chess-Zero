// The engine contract's Search over SerialMcts or BatchedMcts: a fresh tree per call, at most params.nodes simulations
// It yields and checks the abort flag before each step; a step already in flight always completes and commits

import { compareMoveIds, type MoveId } from '../chess/move.js';
import { ChessState } from '../chess/state.js';
import type { Evaluator, RootChild, Search, SearchParams, SearchResult, Wdl } from '../engine/contract.js';
import { BatchedMcts } from './batched.js';
import { MctsError } from './errors.js';
import type { RootEdgeStatistics } from './report.js';
import { SerialMcts, type MctsOptions } from './serial.js';

// move is the most visited root move (ties: larger prior, then smaller MoveId), or the highest prior if no simulation ran
// children lists every legal root move in that order; an unvisited move reports q = params.unvisitedValue
// nodes counts completed simulations, which excludes the root evaluation
export function createSerialPuctSearch(): Search {
  return puctSearch(
    (root, evaluator, puct) => SerialMcts.create(root, evaluator, { puct }),
    (mcts) => mcts.runSimulation(),
  );
}

// One yield, abort check and progress call per batch; the last batch is cut so nodes still equals params.nodes
export function createBatchedPuctSearch(batchSize: number): Search {
  if (!Number.isSafeInteger(batchSize) || batchSize < 1) {
    throw new MctsError('invalid-options', `batchSize must be a safe integer ≥ 1, received ${String(batchSize)}`);
  }
  return puctSearch(
    (root, evaluator, puct) => BatchedMcts.create(root, evaluator, { puct, batchSize }),
    (mcts, remaining) => mcts.runBatch(remaining),
  );
}

export interface PuctTree {
  readonly simulations: number;
  rootStatistics(): readonly RootEdgeStatistics[];
  rootWdl(): Wdl | null;
  greedyAction(): MoveId;
}

// Also the Search over GpuBatchedMcts (src/gpu/search.ts); dispose runs after the report is read, however the search ends
export function puctSearch<T extends PuctTree>(
  create: (root: ChessState, evaluator: Evaluator, puct: MctsOptions['puct']) => Promise<T>,
  step: (mcts: T, remaining: number) => Promise<unknown>,
  dispose?: (mcts: T) => void,
): Search {
  return async (start, params, evaluator, options = {}) => {
    validateParams(params);
    const root = ChessState.fromSnapshot(start);
    if (root.status().kind !== 'ongoing') {
      throw new MctsError('terminal-root', `Cannot search a finished game (${root.fen()})`);
    }
    const mcts = await create(root, evaluator, { exploration: params.exploration, unvisitedValue: params.unvisitedValue });
    try {
      // A single legal move needs no search, so this returns before any yield, abort check or progress call
      if (root.legalMoveIds().length === 1) return report(mcts, params, 'only-move');

      while (mcts.simulations < params.nodes) {
        await options.yieldNow?.();
        // Checked before the first step too, so an abort that is already set runs nothing
        if (options.signal?.aborted) break;
        await step(mcts, params.nodes - mcts.simulations);
        // The step has committed, so a throwing callback cannot undo it
        options.onProgress?.(Object.freeze({ nodes: mcts.simulations, best: chooseMove(mcts) }));
      }
      return report(mcts, params, mcts.simulations === params.nodes ? 'budget' : 'aborted');
    } finally {
      dispose?.(mcts);
    }
  };
}

function validateParams(params: SearchParams): void {
  if (typeof params !== 'object' || params === null) {
    throw new MctsError('unsupported-params', `Search parameters must be an object, received ${String(params)}`);
  }
  if (params.algorithm !== 'puct' || params.backend !== 'cpu') {
    throw new MctsError(
      'unsupported-params',
      `This search supports algorithm 'puct' on backend 'cpu', received '${String(params.algorithm)}' on '${String(params.backend)}'`,
    );
  }
  // Temperature sampling is not implemented, so a nonzero temperature is rejected rather than ignored
  if (params.moveTemperature !== 0) {
    throw new MctsError('unsupported-params', `Move temperature must be 0 (most visited move), received ${String(params.moveTemperature)}`);
  }
  if (!Number.isSafeInteger(params.nodes) || params.nodes < 1) {
    throw new MctsError('invalid-budget', `nodes must be a safe integer ≥ 1, received ${String(params.nodes)}`);
  }
  // exploration and unvisitedValue are validated by create()
  // seed is not read: with temperature 0 and no root noise the search has no randomness
}

function chooseMove(mcts: PuctTree): MoveId {
  if (mcts.simulations >= 1) return mcts.greedyAction();
  return [...mcts.rootStatistics()].sort(byVisitsThenPriorThenMove)[0]!.action;
}

function report(mcts: PuctTree, params: SearchParams, stopReason: SearchResult['stopReason']): SearchResult {
  const children: RootChild[] = [...mcts.rootStatistics()].sort(byVisitsThenPriorThenMove).map((edge) =>
    Object.freeze({
      move: edge.action,
      visits: edge.visits,
      // The contract requires a number, so an unvisited move reports the value selection assumed for it
      q: edge.q ?? params.unvisitedValue,
      prior: edge.prior,
    }),
  );
  const wdl = mcts.rootWdl();
  return Object.freeze({
    move: chooseMove(mcts),
    rootWdl: wdl === null ? null : Object.freeze({ w: wdl.w, d: wdl.d, l: wdl.l }),
    nodes: mcts.simulations,
    children: Object.freeze(children),
    stopReason,
  });
}

// The same order as greedyAction, so children[0] is the reported move whenever a simulation ran
function byVisitsThenPriorThenMove(a: RootEdgeStatistics, b: RootEdgeStatistics): number {
  if (a.visits !== b.visits) return a.visits > b.visits ? -1 : 1;
  if (a.prior !== b.prior) return a.prior > b.prior ? -1 : 1;
  return compareMoveIds(a.action, b.action);
}
