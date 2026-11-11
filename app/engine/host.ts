import type { ChessStateSnapshot } from '../../src/index.js';
import type { SearchParams } from '../../src/engine/contract.js';
import type { EngineReport } from '../controller';
import type { Device, EngineChoice } from '../models';

export type HostMessage =
  | { readonly type: 'loading' }
  | { readonly type: 'loadProgress'; readonly loaded: number; readonly total: number }
  /** device is where a model's network actually runs, which is the CPU when WebGPU was asked for but failed */
  | { readonly type: 'ready'; readonly device?: Device }
  | { readonly type: 'error'; readonly message: string; readonly requestId?: number }
  | { readonly type: 'result'; readonly requestId: number; readonly report: EngineReport }
  | { readonly type: 'log'; readonly message: string };

export type WorkerRequest =
  | { readonly type: 'init'; readonly engine: EngineChoice }
  | { readonly type: 'search'; readonly requestId: number; readonly start: ChessStateSnapshot; readonly params: SearchParams }
  | { readonly type: 'stop'; readonly requestId: number };

export interface EngineHost {
  init(engine: EngineChoice): void;
  search(requestId: number, start: ChessStateSnapshot, params: SearchParams): void;
  stop(requestId: number): void;
  dispose(): void;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
