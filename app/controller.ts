import type { Side } from '../src/index.js';
import type { RootChild, SearchProgress, SearchResult } from '../src/engine/contract.js';

export type EngineReport = SearchResult & { readonly timeMs: number };
export type EngineProgressReport = SearchProgress & { readonly timeMs: number };

export interface Position {
  readonly sideToMove: Side;
  readonly ply: number;
  history(): readonly string[];
  play(move: string): this;
  status(): { readonly kind: string };
}

export type GameResult<P extends Position> = ReturnType<P['status']>;

export interface Rules<P extends Position> {
  initial(): P;
  rewind(position: P, plies: number): P;
  /** undefined for an illegal move */
  legalMove(position: P, move: string): { readonly id: string; readonly label: string } | undefined;
}

type EngineStatus =
  | { readonly kind: 'loading' }
  | { readonly kind: 'ready' }
  | { readonly kind: 'error'; readonly message: string };

export type PlayerKind = 'human' | 'engine';
export type Players = Readonly<Record<Side, PlayerKind>>;

// requestId is null while it is the engine's turn but the engine cannot take a request yet
export type Turn<P extends Position> =
  | { readonly kind: 'human' }
  | { readonly kind: 'engine'; readonly requestId: number | null }
  | { readonly kind: 'over'; readonly result: GameResult<P> };

export interface LastSearch<P extends Position> {
  readonly root: P;
  readonly report: EngineReport | EngineProgressReport;
}

interface RedoPly<P extends Position> {
  readonly move: string;
  readonly label: string;
  readonly search: LastSearch<P> | null;
}

export interface GameState<P extends Position> {
  readonly rules: Rules<P>;
  readonly position: P;
  readonly labels: readonly string[];
  readonly players: Players;
  readonly turn: Turn<P>;
  /** Stale while that side is human-controlled */
  readonly engines: Readonly<Record<Side, EngineStatus>>;
  readonly lastSearch: LastSearch<P> | null;
  /** Parallel to labels; null for a human move */
  readonly searches: readonly (LastSearch<P> | null)[];
  /** Most recent last; any new move clears them */
  readonly redo: readonly (readonly RedoPly<P>[])[];
  /** Stale once requestId no longer matches the turn's; read it through currentProgress */
  readonly progress: { readonly requestId: number; readonly search: LastSearch<P> } | null;
  readonly nextRequestId: number;
}

export type GameEvent<P extends Position> =
  | { readonly type: 'engineLoading'; readonly side: Side }
  | { readonly type: 'engineReady'; readonly side: Side }
  | { readonly type: 'engineError'; readonly side: Side; readonly message: string; readonly requestId?: number }
  | { readonly type: 'retry'; readonly side: Side }
  | { readonly type: 'humanMove'; readonly move: string }
  | { readonly type: 'engineMove'; readonly requestId: number; readonly report: EngineReport }
  /** The side to move's search is still running; updates the live best move without ending the turn */
  | { readonly type: 'engineProgress'; readonly requestId: number; readonly report: EngineProgressReport }
  /** Takes back the last move; against the engine, back to the human's previous move so the engine does not replay at once */
  | { readonly type: 'undo' }
  | { readonly type: 'redo' }
  | { readonly type: 'setPlayers'; readonly players: Players }
  | { readonly type: 'newGame'; readonly players: Players; readonly start?: P }
  | { readonly type: 'goto'; readonly ply: number }
  | { readonly type: 'loadGame'; readonly position: P; readonly labels: readonly string[] };

export function createGame<P extends Position>(rules: Rules<P>, players: Players, start: P = rules.initial()): GameState<P> {
  return advance({
    rules,
    position: start,
    labels: [],
    players,
    turn: { kind: 'human' },
    engines: { w: { kind: 'loading' }, b: { kind: 'loading' } },
    lastSearch: null,
    searches: [],
    redo: [],
    progress: null,
    nextRequestId: 1,
  });
}

export function reduce<P extends Position>(state: GameState<P>, event: GameEvent<P>): GameState<P> {
  switch (event.type) {
    case 'engineLoading':
      return withEngine(state, event.side, { kind: 'loading' });

    case 'engineReady':
      return withEngine(state, event.side, { kind: 'ready' });

    case 'engineError':
      if (event.requestId !== undefined && !awaiting(state, event.requestId)) return state;
      return withEngine(state, event.side, { kind: 'error', message: event.message });

    case 'retry':
      return state.engines[event.side].kind === 'error' ? withEngine(state, event.side, { kind: 'loading' }) : state;

    case 'humanMove': {
      if (state.turn.kind === 'over') return state;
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

    case 'engineMove': {
      if (!awaiting(state, event.requestId)) return state;
      const legal = state.rules.legalMove(state.position, event.report.move);
      if (!legal) {
        return withEngine(state, state.position.sideToMove, { kind: 'error', message: `Engine played an illegal move: ${event.report.move}` });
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

    case 'engineProgress':
      if (!awaiting(state, event.requestId)) return state;
      return { ...state, progress: { requestId: event.requestId, search: { root: state.position, report: event.report } } };

    case 'undo': {
      const moves = state.position.history();
      if (moves.length === 0) return state;
      const startSide = state.rules.rewind(state.position, 0).sideToMove;
      const sideAfter = (plies: number): Side => (plies % 2 === 0 ? startSide : other(startSide));
      // Only skip back past engine replies when exactly one side is human; two humans or two engines just take back one ply
      const soloHuman: Side | null =
        state.players.w === 'human' && state.players.b === 'engine' ? 'w' : state.players.b === 'human' && state.players.w === 'engine' ? 'b' : null;
      let keep = moves.length - 1;
      while (keep > 0 && soloHuman !== null && sideAfter(keep) !== soloHuman) keep--;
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

    case 'setPlayers': {
      if (state.players.w === event.players.w && state.players.b === event.players.b) return state;
      if (state.turn.kind === 'over') return { ...state, players: event.players };
      // Still the engine's move for the side to move: keep its search running instead of restarting it
      if (state.turn.kind === 'engine' && event.players[state.position.sideToMove] === 'engine') return { ...state, players: event.players };
      return advance({ ...state, players: event.players });
    }

    case 'newGame':
      return advance({
        ...state,
        position: event.start ?? state.rules.initial(),
        labels: [],
        players: event.players,
        lastSearch: null,
        searches: [],
        redo: [],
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
        redo: all.slice(event.ply).reverse().map((ply) => [ply]),
      });
    }

    case 'loadGame':
      if (event.labels.length !== event.position.history().length) return state;
      return advance({
        ...state,
        position: event.position,
        labels: event.labels,
        lastSearch: null,
        searches: event.labels.map(() => null),
        redo: [],
      });
  }
}

export function pendingRequest<P extends Position>(turn: Turn<P>): number | null {
  return turn.kind === 'engine' ? turn.requestId : null;
}

/** The side to move's search as it stands right now, once it has sent at least one progress tick for the current turn */
export function currentProgress<P extends Position>(state: GameState<P>): LastSearch<P> | null {
  return state.progress && awaiting(state, state.progress.requestId) ? state.progress.search : null;
}

export function other(side: Side): Side {
  return side === 'w' ? 'b' : 'w';
}

function awaiting<P extends Position>(state: GameState<P>, requestId: number): boolean {
  return pendingRequest(state.turn) === requestId;
}

function startEngineTurn<P extends Position>(state: GameState<P>): GameState<P> {
  const side = state.position.sideToMove;
  return withEngine({ ...state, turn: { kind: 'engine', requestId: null } }, side, state.engines[side]);
}

// Also updates the turn when that side is the one to move
function withEngine<P extends Position>(state: GameState<P>, side: Side, status: EngineStatus): GameState<P> {
  const next = { ...state, engines: { ...state.engines, [side]: status } };
  const { turn } = state;
  if (turn.kind !== 'engine' || state.position.sideToMove !== side) return next;
  if (status.kind !== 'ready') return { ...next, turn: { kind: 'engine', requestId: null } };
  if (turn.requestId !== null) return next;
  return { ...next, turn: { kind: 'engine', requestId: state.nextRequestId }, nextRequestId: state.nextRequestId + 1 };
}

function latestSearch<P extends Position>(searches: readonly (LastSearch<P> | null)[]): LastSearch<P> | null {
  for (let i = searches.length - 1; i >= 0; i--) if (searches[i]) return searches[i]!;
  return null;
}

function advance<P extends Position>(state: GameState<P>): GameState<P> {
  const status = state.position.status() as GameResult<P>;
  if (status.kind !== 'ongoing') return { ...state, turn: { kind: 'over', result: status } };
  const side = state.position.sideToMove;
  if (state.players[side] === 'human') return { ...state, turn: { kind: 'human' } };
  return startEngineTurn(state);
}

// Opening randomization: a root move with probability proportional to visits^(1/temperature), among the moves with at
// least minShare of the most-visited move's visits. null when no move was visited (an only-move result), so the caller
// keeps the engine's choice
export function sampleByVisits(children: readonly RootChild[], random: () => number, temperature = 1, minShare = 0): string | null {
  const most = children.reduce((max, child) => Math.max(max, child.visits), 0);
  if (most === 0) return null;
  const candidates = children
    .filter((child) => child.visits > 0 && child.visits >= minShare * most)
    // Relative to the most visited, so the powers stay in range
    .map((child) => ({ move: child.move, weight: (child.visits / most) ** (1 / temperature) }));
  const total = candidates.reduce((sum, candidate) => sum + candidate.weight, 0);
  let pick = random() * total;
  for (const candidate of candidates) {
    pick -= candidate.weight;
    if (pick < 0) return candidate.move;
  }
  // random() returned 1 or floating-point slack: the last candidate
  return candidates.at(-1)!.move;
}
