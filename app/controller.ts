import { ChessState, opponent, type Color, type DrawReason, type LegalMove } from '../src/index.js';
import type { SearchResult } from '../src/engine/contract.js';

export type EngineReport = SearchResult & { readonly timeMs: number };

export type GameResult =
  | { readonly kind: 'checkmate'; readonly winner: Color }
  | { readonly kind: 'draw'; readonly reasons: readonly DrawReason[] }
  | { readonly kind: 'resign'; readonly winner: Color };

export type EngineStatus =
  | { readonly kind: 'loading' }
  | { readonly kind: 'ready' }
  | { readonly kind: 'error'; readonly message: string };

// requestId is null while it is the engine's turn but the engine cannot take a request yet
// 'paused' is an engine-vs-engine turn waiting for a 'step' event before the engine searches
export type Turn =
  | { readonly kind: 'human' }
  | { readonly kind: 'paused' }
  | { readonly kind: 'engine'; readonly requestId: number | null }
  | { readonly kind: 'over'; readonly result: GameResult };

export interface GameState {
  readonly position: ChessState;
  readonly sans: readonly string[];
  /** null when the engine plays both sides */
  readonly human: Color | null;
  readonly turn: Turn;
  readonly engine: EngineStatus;
  /** The engine's last search and the position it searched from */
  readonly lastSearch: { readonly root: ChessState; readonly report: EngineReport } | null;
  readonly nextRequestId: number;
}

export type GameEvent =
  | { readonly type: 'engineLoading' }
  | { readonly type: 'engineReady' }
  | { readonly type: 'engineError'; readonly message: string; readonly requestId?: number }
  | { readonly type: 'retry' }
  | { readonly type: 'humanMove'; readonly move: string }
  | { readonly type: 'step' }
  | { readonly type: 'engineMove'; readonly requestId: number; readonly report: EngineReport }
  | { readonly type: 'resign' }
  | { readonly type: 'newGame'; readonly human: Color | null; readonly start?: ChessState };

export function createGame(human: Color | null, start: ChessState = ChessState.initial()): GameState {
  return advance({
    position: start,
    sans: [],
    human,
    turn: { kind: 'human' },
    engine: { kind: 'loading' },
    lastSearch: null,
    nextRequestId: 1,
  });
}

export function reduce(state: GameState, event: GameEvent): GameState {
  switch (event.type) {
    case 'engineLoading':
      return withEngine(state, { kind: 'loading' });

    case 'engineReady':
      return withEngine(state, { kind: 'ready' });

    case 'engineError':
      if (event.requestId !== undefined && !awaiting(state, event.requestId)) return state;
      return withEngine(state, { kind: 'error', message: event.message });

    case 'retry':
      return state.engine.kind === 'error' ? withEngine(state, { kind: 'loading' }) : state;

    case 'humanMove': {
      if (state.turn.kind !== 'human') return state;
      const legal = findLegal(state.position, event.move);
      if (!legal) return state;
      return advance({ ...state, position: state.position.play(legal.id), sans: [...state.sans, legal.san] });
    }

    case 'step':
      if (state.turn.kind !== 'paused') return state;
      return withEngine({ ...state, turn: { kind: 'engine', requestId: null } }, state.engine);

    case 'engineMove': {
      if (!awaiting(state, event.requestId)) return state;
      const legal = findLegal(state.position, event.report.move);
      if (!legal) {
        return withEngine(state, { kind: 'error', message: `Engine played an illegal move: ${event.report.move}` });
      }
      return advance({
        ...state,
        position: state.position.play(legal.id),
        sans: [...state.sans, legal.san],
        lastSearch: { root: state.position, report: event.report },
      });
    }

    case 'resign':
      if (state.turn.kind === 'over' || state.human === null) return state;
      return { ...state, turn: { kind: 'over', result: { kind: 'resign', winner: opponent(state.human) } } };

    case 'newGame':
      return advance({
        ...state,
        position: event.start ?? ChessState.initial(),
        sans: [],
        human: event.human,
        lastSearch: null,
      });
  }
}

export function resultScore(result: GameResult): '1-0' | '0-1' | '1/2-1/2' {
  if (result.kind === 'draw') return '1/2-1/2';
  return result.winner === 'w' ? '1-0' : '0-1';
}

function findLegal(position: ChessState, move: string): LegalMove | undefined {
  try {
    return position.findLegalMove(move);
  } catch {
    return undefined;
  }
}

function awaiting(state: GameState, requestId: number): boolean {
  return state.turn.kind === 'engine' && state.turn.requestId === requestId;
}

// A ready engine gets a fresh request id; any other status drops the pending request
function withEngine(state: GameState, engine: EngineStatus): GameState {
  const next = { ...state, engine };
  if (state.turn.kind !== 'engine') return next;
  if (engine.kind !== 'ready') return { ...next, turn: { kind: 'engine', requestId: null } };
  if (state.turn.requestId !== null) return next;
  return { ...next, turn: { kind: 'engine', requestId: state.nextRequestId }, nextRequestId: state.nextRequestId + 1 };
}

function advance(state: GameState): GameState {
  const status = state.position.status();
  if (status.kind === 'checkmate') return { ...state, turn: { kind: 'over', result: status } };
  if (status.kind === 'draw') return { ...state, turn: { kind: 'over', result: status } };
  if (state.human === null) return { ...state, turn: { kind: 'paused' } };
  if (state.position.sideToMove === state.human) return { ...state, turn: { kind: 'human' } };
  return withEngine({ ...state, turn: { kind: 'engine', requestId: null } }, state.engine);
}
