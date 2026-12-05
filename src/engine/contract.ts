// Interfaces shared by the UI, the search, and the evaluator
// Every value and WDL is from the perspective of the side to move in the position it describes

import type { MoveId } from '../chess/move.js';
import type { ChessState, ChessStateSnapshot } from '../chess/state.js';
import type { ExplorationSchedule } from '../search/exploration.js';

export interface Wdl {
  readonly w: number;
  readonly d: number;
  readonly l: number;
}

export interface Evaluation {
  /** Legal moves only, summing to 1 */
  readonly priors: ReadonlyMap<MoveId, number>;
  readonly wdl: Wdl;
}

export interface Evaluator {
  evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]>;
  dispose(): Promise<void>;
}

export interface ModelEntry {
  readonly id: string;
  readonly name: string;
  readonly url: string;
  readonly bytes: number;
  readonly sha256: string;
  /** Evaluator-specific settings; see Lc0ModelOptions */
  readonly options?: Readonly<Record<string, unknown>>;
}

// exploration is read only by PUCT and seed only by PMCTS; unvisitedValue is the q reported for an unvisited move
export interface SearchParams {
  readonly nodes: number;
  readonly exploration: ExplorationSchedule;
  readonly unvisitedValue: number;
  readonly seed: number;
}

export interface RootChild {
  readonly move: MoveId;
  readonly visits: number;
  readonly q: number;
  readonly prior: number;
}

export interface SearchResult {
  readonly move: MoveId;
  readonly rootWdl: Wdl | null;
  readonly nodes: number;
  /** Most visits first, then larger prior, then smaller MoveId */
  readonly children: readonly RootChild[];
  readonly stopReason: 'budget' | 'aborted' | 'only-move';
}

/** Structurally satisfied by the browser's AbortSignal */
export interface AbortFlag {
  readonly aborted: boolean;
}

export interface SearchOptions {
  readonly signal?: AbortFlag;
  /** Call often, e.g. once per simulation; the host throttles it and uses it to process stop messages */
  readonly yieldNow?: () => Promise<void>;
}

export type Search = (
  start: ChessStateSnapshot,
  params: SearchParams,
  evaluator: Evaluator,
  options?: SearchOptions,
) => Promise<SearchResult>;
