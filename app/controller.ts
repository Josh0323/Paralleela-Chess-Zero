import type { Side } from '../src/index.js';
import type { SearchProgress, SearchResult } from '../src/engine/contract.js';

export type EngineReport = SearchResult & { readonly timeMs: number };
/** The root as it stands while a search is still running */
export type EngineProgressReport = SearchProgress & { readonly timeMs: number };

/** What the controller needs from a game's positions; ChessState and Connect4State have it */
export interface Position {
  readonly sideToMove: Side;
  readonly ply: number;
  history(): readonly string[];
  play(move: string): this;
  status(): { readonly kind: string };
}

/** A finished position's status: checkmate or a draw in chess, four in a row or a full board in Connect 4 */
export type GameResult<P extends Position> = ReturnType<P['status']>;

/** The rest of what the controller needs from a game */
export interface Rules<P extends Position> {
  initial(): P;
  /** The position after the first plies moves of position's game */
  rewind(position: P, plies: number): P;
  /** A legal move's id and how the move list shows it (SAN in chess), or undefined for an illegal move */
  legalMove(position: P, move: string): { readonly id: string; readonly label: string } | undefined;
}

type EngineStatus =
  | { readonly kind: 'loading' }
  | { readonly kind: 'ready' }
  | { readonly kind: 'error'; readonly message: string };

/** A side the human plays against the engine, 'both' for analysis (the human moves both sides), null for engine vs engine */
export type Sides = Side | 'both' | null;

// requestId is null while it is the engine's turn but the engine cannot take a request yet
// 'paused' is an engine-vs-engine turn waiting for a 'step' event before the engine searches
// 'analysis' lets the human move either side while the engine searches the position without playing; requestId is
// null until the engine can take a request, and also once the position's analysis has arrived
type Turn<P extends Position> =
  | { readonly kind: 'human' }
  | { readonly kind: 'paused' }
  | { readonly kind: 'engine'; readonly requestId: number | null }
  | { readonly kind: 'analysis'; readonly requestId: number | null }
  | { readonly kind: 'over'; readonly result: GameResult<P> };

export interface LastSearch<P extends Position> {
  readonly root: P;
  /** A finished search's report, or a live one while it is still running */
  readonly report: EngineReport | EngineProgressReport;
}

/** One ply taken back, with what is needed to replay it exactly */
interface RedoPly<P extends Position> {
  readonly move: string;
  readonly label: string;
  readonly search: LastSearch<P> | null;
}

export interface GameState<P extends Position> {
  readonly rules: Rules<P>;
  readonly position: P;
  /** How the move list shows each move of position.history() */
  readonly labels: readonly string[];
  readonly human: Sides;
  readonly turn: Turn<P>;
  readonly engine: EngineStatus;
  /** The engine's last search and the position it searched from */
  readonly lastSearch: LastSearch<P> | null;
  /** The engine search behind each ply, null for a human move; parallel to labels */
  readonly searches: readonly (LastSearch<P> | null)[];
  /** Take-backs not yet replayed, most recent last; any new move clears them */
  readonly redo: readonly (readonly RedoPly<P>[])[];
  /** The latest analysis search; it describes the current position only while its root is state.position */
  readonly analysis: LastSearch<P> | null;
  readonly nextRequestId: number;
}

export type GameEvent<P extends Position> =
  | { readonly type: 'engineLoading' }
  | { readonly type: 'engineReady' }
  | { readonly type: 'engineError'; readonly message: string; readonly requestId?: number }
  | { readonly type: 'retry' }
  | { readonly type: 'humanMove'; readonly move: string }
  | { readonly type: 'step' }
  | { readonly type: 'engineMove'; readonly requestId: number; readonly report: EngineReport }
  /** The analysed position's search is still running; updates the live best move without ending the turn */
  | { readonly type: 'engineProgress'; readonly requestId: number; readonly report: EngineProgressReport }
  /** Takes back the last move; against the engine, back to the human's previous move so the engine does not replay at once */
  | { readonly type: 'undo' }
  /** Replays the most recent take-back */
  | { readonly type: 'redo' }
  /** Changes who plays which side and keeps the position, e.g. to take over from the engine mid-game */
  | { readonly type: 'setHuman'; readonly human: Sides }
  | { readonly type: 'newGame'; readonly human: Sides; readonly start?: P }
  /** Moves to the position after `ply` moves of the game, counting the take-backs not yet replayed */
  | { readonly type: 'goto'; readonly ply: number }
  /** Searches the analysed position again, e.g. after the node budget or search mode changed */
  | { readonly type: 'reanalyse' }
  /** Replaces the game with a loaded one, keeping who plays which side; labels has one entry per move of position.history() */
  | { readonly type: 'loadGame'; readonly position: P; readonly labels: readonly string[] };

export function createGame<P extends Position>(rules: Rules<P>, human: Sides, start: P = rules.initial()): GameState<P> {
  return advance({
    rules,
    position: start,
    labels: [],
    human,
    turn: { kind: 'human' },
    engine: { kind: 'loading' },
    lastSearch: null,
    searches: [],
    redo: [],
    analysis: null,
    nextRequestId: 1,
  });
}

export function reduce<P extends Position>(state: GameState<P>, event: GameEvent<P>): GameState<P> {
  switch (event.type) {
    // A new network gives a new analysis
    case 'engineLoading':
      return withEngine({ ...state, analysis: null }, { kind: 'loading' });

    case 'engineReady':
      return withEngine(state, { kind: 'ready' });

    case 'engineError':
      if (event.requestId !== undefined && !awaiting(state, event.requestId)) return state;
      return withEngine(state, { kind: 'error', message: event.message });

    case 'retry':
      return state.engine.kind === 'error' ? withEngine(state, { kind: 'loading' }) : state;

    case 'humanMove': {
      if (state.turn.kind !== 'human' && state.turn.kind !== 'analysis') return state;
      const legal = state.rules.legalMove(state.position, event.move);
      if (!legal) return state;
      // Playing the game's next move follows the game instead of discarding the rest of it
      if (state.redo.at(-1)?.[0]?.move === legal.id) return reduce(state, { type: 'goto', ply: state.labels.length + 1 });
      return advance({
        ...state,
        position: state.position.play(legal.id),
        labels: [...state.labels, legal.label],
        searches: [...state.searches, null],
        redo: [],
      });
    }

    case 'step':
      if (state.turn.kind !== 'paused') return state;
      return withEngine({ ...state, turn: { kind: 'engine', requestId: null } }, state.engine);

    case 'engineMove': {
      if (!awaiting(state, event.requestId)) return state;
      if (state.turn.kind === 'analysis') return { ...state, turn: { kind: 'analysis', requestId: null }, analysis: { root: state.position, report: event.report } };
      const legal = state.rules.legalMove(state.position, event.report.move);
      if (!legal) {
        return withEngine(state, { kind: 'error', message: `Engine played an illegal move: ${event.report.move}` });
      }
      const search = { root: state.position, report: event.report };
      return advance({
        ...state,
        position: state.position.play(legal.id),
        labels: [...state.labels, legal.label],
        lastSearch: search,
        searches: [...state.searches, search],
        redo: [],
      });
    }

    // Only while analysing: the request stays in flight, and only its live best-move report changes
    case 'engineProgress':
      if (!awaiting(state, event.requestId) || state.turn.kind !== 'analysis') return state;
      return { ...state, analysis: { root: state.position, report: event.report } };

    case 'undo': {
      const moves = state.position.history();
      if (moves.length === 0) return state;
      const startSide = state.rules.rewind(state.position, 0).sideToMove;
      const sideAfter = (plies: number): Side => (plies % 2 === 0 ? startSide : other(startSide));
      let keep = moves.length - 1;
      while (keep > 0 && isSide(state.human) && sideAfter(keep) !== state.human) keep--;
      const searches = state.searches.slice(0, keep);
      const taken = moves.slice(keep).map((move, i) => ({ move, label: state.labels[keep + i]!, search: state.searches[keep + i] ?? null }));
      return advance({
        ...state,
        position: state.rules.rewind(state.position, keep),
        labels: state.labels.slice(0, keep),
        lastSearch: latestSearch(searches),
        searches,
        redo: [...state.redo, taken],
      });
    }

    case 'redo': {
      const taken = state.redo.at(-1);
      if (!taken) return state;
      let position = state.position;
      for (const ply of taken) position = position.play(ply.move);
      const searches = [...state.searches, ...taken.map((ply) => ply.search)];
      return advance({
        ...state,
        position,
        labels: [...state.labels, ...taken.map((ply) => ply.label)],
        lastSearch: latestSearch(searches),
        searches,
        redo: state.redo.slice(0, -1),
      });
    }

    case 'setHuman': {
      if (state.human === event.human) return state;
      if (state.turn.kind === 'over') return { ...state, human: event.human };
      // Still the engine's move: keep its search running instead of restarting or pausing it
      if (state.turn.kind === 'engine' && event.human !== 'both' && event.human !== state.position.sideToMove) return { ...state, human: event.human };
      return advance({ ...state, human: event.human });
    }

    case 'newGame':
      return advance({
        ...state,
        position: event.start ?? state.rules.initial(),
        labels: [],
        human: event.human,
        lastSearch: null,
        searches: [],
        redo: [],
        analysis: null,
      });

    case 'goto': {
      const moves = state.position.history();
      const played: RedoPly<P>[] = moves.map((move, i) => ({ move, label: state.labels[i]!, search: state.searches[i] ?? null }));
      const all = [...played, ...[...state.redo].reverse().flat()];
      if (!Number.isInteger(event.ply) || event.ply < 0 || event.ply > all.length || event.ply === moves.length) return state;
      const kept = all.slice(0, event.ply);
      const searches = kept.map((ply) => ply.search);
      let position = state.rules.rewind(state.position, Math.min(event.ply, moves.length));
      for (const ply of kept.slice(moves.length)) position = position.play(ply.move);
      return advance({
        ...state,
        position,
        labels: kept.map((ply) => ply.label),
        lastSearch: latestSearch(searches),
        searches,
        // One ply per take-back, so the right arrow steps through the rest of the game a move at a time
        redo: all.slice(event.ply).reverse().map((ply) => [ply]),
      });
    }

    case 'reanalyse':
      if (state.turn.kind !== 'analysis') return state;
      return withEngine({ ...state, turn: { kind: 'analysis', requestId: null }, analysis: null }, state.engine);

    case 'loadGame':
      if (event.labels.length !== event.position.history().length) return state;
      return advance({
        ...state,
        position: event.position,
        labels: event.labels,
        lastSearch: null,
        searches: event.labels.map(() => null),
        redo: [],
        analysis: null,
      });
  }
}

/** The search the host should be running, if any */
export function pendingRequest<P extends Position>(turn: Turn<P>): number | null {
  return turn.kind === 'engine' || turn.kind === 'analysis' ? turn.requestId : null;
}

/** The analysis of the current position, once it has arrived */
export function currentAnalysis<P extends Position>(state: GameState<P>): LastSearch<P> | null {
  return state.analysis?.root === state.position ? state.analysis : null;
}

function isSide(human: Sides): human is Side {
  return human === 'w' || human === 'b';
}

export function other(side: Side): Side {
  return side === 'w' ? 'b' : 'w';
}

function awaiting<P extends Position>(state: GameState<P>, requestId: number): boolean {
  return pendingRequest(state.turn) === requestId;
}

// A ready engine gets a fresh request id, unless the position is already analysed; any other status drops the pending request
function withEngine<P extends Position>(state: GameState<P>, engine: EngineStatus): GameState<P> {
  const next = { ...state, engine };
  const { turn } = state;
  if (turn.kind !== 'engine' && turn.kind !== 'analysis') return next;
  if (engine.kind !== 'ready') return { ...next, turn: { kind: turn.kind, requestId: null } };
  if (turn.requestId !== null || (turn.kind === 'analysis' && currentAnalysis(state))) return next;
  return { ...next, turn: { kind: turn.kind, requestId: state.nextRequestId }, nextRequestId: state.nextRequestId + 1 };
}

function latestSearch<P extends Position>(searches: readonly (LastSearch<P> | null)[]): LastSearch<P> | null {
  for (let i = searches.length - 1; i >= 0; i--) if (searches[i]) return searches[i]!;
  return null;
}

function advance<P extends Position>(state: GameState<P>): GameState<P> {
  const status = state.position.status() as GameResult<P>;
  if (status.kind !== 'ongoing') return { ...state, turn: { kind: 'over', result: status } };
  if (state.human === null) return { ...state, turn: { kind: 'paused' } };
  if (state.human === 'both') return withEngine({ ...state, turn: { kind: 'analysis', requestId: null } }, state.engine);
  if (state.position.sideToMove === state.human) return { ...state, turn: { kind: 'human' } };
  return withEngine({ ...state, turn: { kind: 'engine', requestId: null } }, state.engine);
}
