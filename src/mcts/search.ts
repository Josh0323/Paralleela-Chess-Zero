/**
 * The serial MCTS core behind the engine contract's Search type, a drop-in replacement for createRandomMover()
 *
 * Each call builds a fresh tree from the history-preserving snapshot, runs at most params.nodes simulations, and reports the root
 * Before each simulation it awaits yieldNow, so the worker can process a stop message, and then checks the abort flag
 * A simulation already in flight always completes and commits, so an abort never leaves a half-applied simulation
 * The returned function holds no state between calls, so one instance can serve every request of a worker
 *
 * This module reads the core only through SerialMcts and its reports, and adds no search arithmetic of its own
 * Its only computations are comparisons for ordering and the substitution of unvisitedValue for an unvisited Q
 */

import { compareMoveIds, type MoveId } from '../chess/move.js';
import { ChessState } from '../chess/state.js';
import type { RootChild, Search, SearchParams, SearchResult } from '../engine/contract.js';
import { MctsError } from './errors.js';
import type { RootEdgeStatistics } from './report.js';
import { SerialMcts } from './serial.js';

/**
 * Creates the serial CPU PUCT search as the contract's Search
 *
 * Contract mapping, from docs/STAGE2A_MCTS_SPEC.md §9.3
 * move: the most visited root move, ties to the larger prior and then the smaller MoveId; the highest-prior move if no simulation ran
 * nodes: completed simulations, which excludes the root evaluation
 * children: every legal root move, sorted by visits, then prior, then MoveId; q is from the root side to move's perspective
 * children[i].q for an unvisited move: params.unvisitedValue, the value selection assumed for it
 * rootWdl: the evaluator's WDL at the root
 * stopReason: 'budget' when params.nodes simulations completed, 'aborted' when the loop stopped early, 'only-move' for one legal move
 *
 * Errors propagate unchanged and are never replaced by a fallback move
 * MctsError 'unsupported-params' or 'invalid-budget' rejects bad parameters before any evaluator call
 * ChessAdapterError 'invalid-snapshot' rejects a snapshot that cannot be replayed
 * MctsError 'terminal-root' rejects a finished game
 * Errors from SerialMcts, the evaluator, yieldNow, and onProgress pass through as thrown
 */
export function createSerialPuctSearch(): Search {
  return async (start, params, evaluator, options = {}) => {
    validateParams(params);
    const root = ChessState.fromSnapshot(start);
    if (root.status().kind !== 'ongoing') {
      throw new MctsError('terminal-root', `Cannot search a finished game (${root.fen()})`);
    }
    const mcts = await SerialMcts.create(root, evaluator, {
      puct: { exploration: params.exploration, unvisitedValue: params.unvisitedValue },
    });

    // U4 and U9: a single legal move needs no search, and this return precedes the first yield, abort check, and progress call
    if (root.legalMoveIds().length === 1) return report(mcts, params, 'only-move');

    while (mcts.simulations < params.nodes) {
      await options.yieldNow?.();
      // Checked before every simulation, including the first, so an abort that is already set runs no simulation
      if (options.signal?.aborted) break;
      await mcts.runSimulation();
      // D19: the simulation has committed, so a throwing callback cannot undo it
      options.onProgress?.(Object.freeze({ nodes: mcts.simulations, best: chooseMove(mcts) }));
    }
    return report(mcts, params, mcts.simulations === params.nodes ? 'budget' : 'aborted');
  };
}

function validateParams(params: SearchParams): void {
  if (typeof params !== 'object' || params === null) {
    throw new MctsError('unsupported-params', `Search parameters must be an object, received ${String(params)}`);
  }
  if (params.algorithm !== 'puct' || params.backend !== 'cpu') {
    throw new MctsError(
      'unsupported-params',
      `The serial search supports algorithm 'puct' on backend 'cpu', received '${String(params.algorithm)}' on '${String(params.backend)}'`,
    );
  }
  // Temperature sampling needs randomness and is planned for Stage 2C, so it is rejected rather than ignored
  if (params.moveTemperature !== 0) {
    throw new MctsError('unsupported-params', `Move temperature must be 0 (most visited move), received ${String(params.moveTemperature)}`);
  }
  if (!Number.isSafeInteger(params.nodes) || params.nodes < 1) {
    throw new MctsError('invalid-budget', `nodes must be a safe integer ≥ 1, received ${String(params.nodes)}`);
  }
  // exploration and unvisitedValue are validated by SerialMcts.create through Stage 1
  // seed is not read: with temperature 0 and no root noise the search has no randomness
}

/** D12 after at least one simulation; otherwise the highest prior, ties to the smaller MoveId (U1) */
function chooseMove(mcts: SerialMcts): MoveId {
  if (mcts.simulations >= 1) return mcts.greedyAction();
  return [...mcts.rootStatistics()].sort(byVisitsThenPriorThenMove)[0]!.action;
}

function report(mcts: SerialMcts, params: SearchParams, stopReason: SearchResult['stopReason']): SearchResult {
  const children: RootChild[] = [...mcts.rootStatistics()].sort(byVisitsThenPriorThenMove).map((edge) =>
    Object.freeze({
      move: edge.action,
      visits: edge.visits,
      // U2: the contract requires a number, so an unvisited move reports the value selection assumed for it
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

// The same strict total order as greedyAction, so children[0] is the reported move whenever a simulation ran
function byVisitsThenPriorThenMove(a: RootEdgeStatistics, b: RootEdgeStatistics): number {
  if (a.visits !== b.visits) return a.visits > b.visits ? -1 : 1;
  if (a.prior !== b.prior) return a.prior > b.prior ? -1 : 1;
  return compareMoveIds(a.action, b.action);
}
