import type { ChessStateSnapshot } from '../../src/index.js';
import type { SearchParams } from '../../src/engine/contract.js';
import type { EngineProgressReport, EngineReport } from '../controller';
import type { Device, EngineChoice, SearchMode } from '../models';

export type HostMessage =
  | { readonly type: 'loading' }
  | { readonly type: 'loadProgress'; readonly loaded: number; readonly total: number }
  /** device is where the network actually runs, which is the CPU when WebGPU was asked for but failed */
  | { readonly type: 'ready'; readonly device: Device }
  | { readonly type: 'error'; readonly message: string; readonly requestId?: number }
  | { readonly type: 'result'; readonly requestId: number; readonly report: EngineReport }
  /** A throttled snapshot of the root while a search is still running */
  | { readonly type: 'progress'; readonly requestId: number; readonly report: EngineProgressReport }
  | { readonly type: 'log'; readonly message: string };

/** What the worker rebuilds the position to search from */
export type PositionRequest = { readonly game: 'chess'; readonly start: ChessStateSnapshot } | { readonly game: 'connect4'; readonly moves: string };

export type WorkerRequest =
  | { readonly type: 'init'; readonly engine: EngineChoice }
  /** mode picks the model's search per move, so it can change mid-game without reloading the network */
  | { readonly type: 'search'; readonly requestId: number; readonly position: PositionRequest; readonly params: SearchParams; readonly mode: SearchMode }
  | { readonly type: 'stop'; readonly requestId: number };

export interface EngineHost {
  init(engine: EngineChoice): void;
  search(requestId: number, position: PositionRequest, params: SearchParams, mode: SearchMode): void;
  stop(requestId: number): void;
  /** Terminates the worker and frees its model; init() spawns a fresh one */
  dispose(): void;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
