import { MUZERO_EXPLORATION, createRng, hash32, type Side } from '../src/index.js';
import type { SearchParams } from '../src/engine/contract.js';
import {
  createGame,
  currentProgress,
  other,
  pendingRequest,
  reduce,
  sampleByVisits,
  type EngineReport,
  type GameEvent,
  type GameState,
  type LastSearch,
  type Players,
  type Position,
  type Rules,
} from './controller';
import { log } from './dom';
import { errorMessage, type EngineHost, type HostMessage, type PositionRequest } from './engine/host';
import { createWorkerHost } from './engine/worker-host';
import { DEVICES, GAMES, loadManifest, type AppModel, type EngineChoice, type Game } from './models';
import { DEFAULT_SETTINGS, loadSettings, saveSettings, type GameSettings } from './settings';
import { HAS_WEBGPU, createView, type Frame, type PanelFrame } from './view';

// Safety caps, not user budgets (the UI exposes the time limit). PMCTS pre-allocates its GPU tree to this size, so it
// stays well under WebGPU's default 128 MiB storage buffer limit
const PMCTS_NODE_CAP = 20_000;
const MCTS_NODE_CAP = 1_000_000;

const SIDES: readonly Side[] = ['w', 'b'];
// When an engine plays both sides, its first plies are sampled by visits so games differ. One bad early drop can decide
// Connect 4, so it gets fewer
const RANDOM_OPENING_PLIES: Readonly<Record<Game, number>> = { chess: 8, connect4: 2 };
// Visits are squared before sampling, and a move needs a quarter of the best move's visits to be considered at all
const RANDOM_OPENING_TEMPERATURE = 0.5;
const RANDOM_OPENING_MIN_SHARE = 0.25;
// Keeps the opening sampler's draws apart from the PMCTS search seeded with hash32(gameSeed + ply)
const OPENING_SALT = 0x6f70656e;

export interface GameUi<P extends Position> {
  readonly game: Game;
  readonly rules: Rules<P>;
  readonly sides: Readonly<Record<Side, string>>;
  readonly start?: P;
  readonly flippable: boolean;
  request(position: P): PositionRequest;
  mountBoard(container: HTMLElement, onMove: (move: string) => void): GameBoard<P>;
  firstMoveNumber(position: P): number;
  readonly loader: Loader<P>;
}

// One collapsed box, for a game with one load format (Connect 4's column list)
export interface SingleLoader<P extends Position> {
  readonly kind: 'single';
  readonly summary: string;
  readonly placeholder: string;
  parse(text: string): { readonly position: P; readonly labels: readonly string[] };
}

// Live-synced position (FEN) and game (PGN) boxes, like lichess's analysis board; either box accepts either format
export interface PositionGameLoader<P extends Position> {
  readonly kind: 'position-game';
  readonly positionLabel: string;
  readonly positionPlaceholder: string;
  readonly gameLabel: string;
  readonly gamePlaceholder: string;
  serializePosition(position: P): string;
  /** labels includes taken-back moves not yet overwritten */
  serializeGame(labels: readonly string[], start: P): string;
  parse(text: string): { readonly position: P; readonly labels: readonly string[] };
}

export type Loader<P extends Position> = SingleLoader<P> | PositionGameLoader<P>;

export interface GameBoard<P extends Position> {
  /** bottom is the side drawn nearest the player */
  draw(state: GameState<P>, canMove: boolean, bottom: Side, search: LastSearch<P> | null): void;
  cancel(): void;
}

interface SideEngine {
  readonly host: EngineHost;
  choice: EngineChoice | null;
  loadPercent: number | null;
}

// Every change goes through dispatch(): reduce() applies the event, syncEngines() starts or stops searches to match, render() redraws
export function renderGame<P extends Position>(root: HTMLElement, ui: GameUi<P>): () => void {
  let disposed = false;
  let settings = loadSettings(ui.game, HAS_WEBGPU);
  let state = createGame(ui.rules, playersOf(settings), ui.start);
  let models: readonly AppModel[] = [];
  let manifestLoaded = false;
  let orientation: Side = 'w';
  let gameSeed = randomSeed();
  /** A finished search held back because its side's "Auto" is off */
  let unplayed: { readonly requestId: number; readonly report: EngineReport; readonly root: P } | null = null;

  const engines: Readonly<Record<Side, SideEngine>> = {
    w: { host: createWorkerHost((message) => onEngineMessage('w', message)), choice: null, loadPercent: null },
    b: { host: createWorkerHost((message) => onEngineMessage('b', message)), choice: null, loadPercent: null },
  };

  const view = createView(root, ui, { humanMove, newGame, flip, goto, loadGame, settingsChanged });

  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
    if (event.key === 'ArrowLeft') {
      view.board.cancel();
      dispatch({ type: 'undo' });
    } else if (event.key === 'ArrowRight' && state.redo.length > 0) {
      dispatch({ type: 'redo' });
    } else {
      return;
    }
    event.preventDefault();
  };
  document.addEventListener('keydown', onKeyDown);

  log(`Game started: ${sidesText(playersOf(settings))}, seed ${gameSeed}`);
  view.syncInputs(settings, models);
  render();
  void loadModels();

  return () => {
    disposed = true;
    document.removeEventListener('keydown', onKeyDown);
    for (const side of SIDES) engines[side].host.dispose();
    root.replaceChildren();
  };

  function dispatch(event: GameEvent<P>): void {
    const prev = state;
    state = reduce(state, event);
    if (state !== prev) syncEngines(prev, state);
    render();
  }

  // The state says which search should be running (turn.requestId); this makes the workers match it
  function syncEngines(prev: GameState<P>, next: GameState<P>): void {
    const prevId = pendingRequest(prev.turn);
    const nextId = pendingRequest(next.turn);
    if (prevId === nextId) return;
    if (prevId !== null) engines[prev.position.sideToMove].host.stop(prevId);
    if (nextId !== null) {
      const side = next.position.sideToMove;
      engines[side].host.search(nextId, ui.request(next.position), searchParams(side, next.position.ply), settings[side].search);
    }
  }

  function searchParams(side: Side, ply: number): SearchParams {
    const cfg = settings[side];
    return {
      nodes: cfg.search === 'pmcts' ? PMCTS_NODE_CAP : MCTS_NODE_CAP,
      timeLimitMs: cfg.timeLimitSeconds * 1000,
      // TODO(Ethan): confirm these PUCT defaults (exploration schedule, unvisited Q)
      exploration: MUZERO_EXPLORATION,
      unvisitedValue: 0,
      seed: hash32(gameSeed + ply),
      batchSize: cfg.batchSize,
    };
  }

  function loadEngine(side: Side): void {
    const cfg = settings[side];
    if (!manifestLoaded || cfg.kind !== 'engine') return;
    const first = models[0];
    if (!first) {
      dispatch({ type: 'engineError', side, message: `No ${GAMES[ui.game]} models in models.json; see the README` });
      return;
    }
    let model = models.find((entry) => entry.id === cfg.engineId);
    if (!model) {
      if (cfg.engineId !== DEFAULT_SETTINGS[side].engineId) {
        log(`${ui.sides[side]}: model ${cfg.engineId} is not in models.json; using ${first.name}`, 'error');
      }
      model = first;
      settings = { ...settings, [side]: { ...cfg, engineId: first.id } };
    }
    const engine = engines[side];
    if (engine.choice?.model.id === model.id && engine.choice.device === cfg.device) return;
    engine.choice = { model, device: cfg.device };
    log(`${ui.sides[side]} engine: ${model.name} on the ${DEVICES[cfg.device]}`);
    engine.host.init(engine.choice);
  }

  function unloadEngine(side: Side): void {
    const engine = engines[side];
    engine.choice = null;
    engine.loadPercent = null;
    engine.host.dispose();
  }

  function onEngineMessage(side: Side, message: HostMessage): void {
    if (disposed) return;
    const name = ui.sides[side];
    switch (message.type) {
      case 'log':
        log(`${name}: ${message.message}`);
        return;
      case 'loading':
        engines[side].loadPercent = null;
        dispatch({ type: 'engineLoading', side });
        return;
      case 'loadProgress':
        engines[side].loadPercent = message.total > 0 ? Math.min(100, Math.floor((100 * message.loaded) / message.total)) : null;
        render();
        return;
      case 'ready':
        engines[side].loadPercent = null;
        log(`${name} engine ready, network on the ${DEVICES[message.device]}`);
        dispatch({ type: 'engineReady', side });
        return;
      case 'error':
        log(`${name} engine error: ${message.message}`, 'error');
        dispatch({ type: 'engineError', side, message: message.message, ...(message.requestId === undefined ? {} : { requestId: message.requestId }) });
        return;
      case 'progress':
        dispatch({ type: 'engineProgress', requestId: message.requestId, report: message.report });
        return;
      case 'result': {
        const { requestId } = message;
        const report = openingMove(message.report);
        const sampled = report.move !== message.report.move ? `, sampled over best ${message.report.move}` : '';
        const summary = `${report.move} (${report.nodes} nodes, ${report.timeMs.toFixed(0)} ms${sampled})`;
        if (settings[side].autoPlay) {
          log(`${name} plays ${summary}`);
          dispatch({ type: 'engineMove', requestId, report });
        } else {
          log(`${name} ready to play ${summary}`);
          unplayed = { requestId, report, root: state.position };
          render();
        }
        return;
      }
    }
  }

  // Seeded per game and ply; a human opponent always faces the best move
  function openingMove(report: EngineReport): EngineReport {
    const ply = state.position.ply;
    if (settings.w.kind !== 'engine' || settings.b.kind !== 'engine' || ply >= RANDOM_OPENING_PLIES[ui.game]) return report;
    const move = sampleByVisits(report.children, createRng(hash32(gameSeed ^ OPENING_SALT) + ply), RANDOM_OPENING_TEMPERATURE, RANDOM_OPENING_MIN_SHARE);
    return move === null ? report : { ...report, move };
  }

  function currentUnplayed(): typeof unplayed {
    return unplayed && pendingRequest(state.turn) === unplayed.requestId ? unplayed : null;
  }

  async function loadModels(): Promise<void> {
    view.setModelStatus('Loading models.json…');
    try {
      models = (await loadManifest()).filter((model) => model.game === ui.game);
      view.setModelStatus(models.length === 0 ? `No ${GAMES[ui.game]} models listed in models.json yet.` : '');
    } catch (error) {
      models = [];
      const message = errorMessage(error);
      log(`Could not load models: ${message}`, 'error');
      view.setModelStatus(`Could not load models: ${message}`, true);
    }
    if (disposed) return;
    manifestLoaded = true;
    loadEngine('w');
    loadEngine('b');
    view.syncInputs(settings, models);
    render();
  }

  function humanMove(move: string): void {
    dispatch({ type: 'humanMove', move });
  }

  function newGame(): void {
    view.board.cancel();
    gameSeed = randomSeed();
    const players = playersOf(settings);
    log(`New game: ${sidesText(players)}, seed ${gameSeed}`);
    dispatch(ui.start ? { type: 'newGame', players, start: ui.start } : { type: 'newGame', players });
  }

  function flip(): void {
    view.board.cancel();
    orientation = other(orientation);
    render();
  }

  function goto(ply: number): void {
    view.board.cancel();
    dispatch({ type: 'goto', ply });
  }

  function loadGame(position: P, labels: readonly string[]): void {
    view.board.cancel();
    gameSeed = randomSeed();
    if (settings.w.kind !== 'human' || settings.b.kind !== 'human') {
      applySettings({ w: { ...settings.w, kind: 'human' }, b: { ...settings.b, kind: 'human' } });
    }
    log(`Loaded ${labels.length} plies, now at ${position}`);
    dispatch({ type: 'loadGame', position, labels });
  }

  function settingsChanged(): void {
    applySettings(view.readSettings(settings));
    // Turning "Auto" on plays a move that is already waiting
    const waiting = currentUnplayed();
    if (waiting && settings[state.position.sideToMove].autoPlay) {
      unplayed = null;
      dispatch({ type: 'engineMove', requestId: waiting.requestId, report: waiting.report });
    }
    render();
  }

  // The time limit, batch size and search mode are read when the next search starts
  function applySettings(next: GameSettings): void {
    const prev = settings;
    settings = next;
    saveSettings(ui.game, settings);
    for (const side of SIDES) {
      if (settings[side].kind === 'engine') loadEngine(side);
      else if (prev[side].kind === 'engine') unloadEngine(side);
    }
    view.syncInputs(settings, models);
    if (prev.w.kind !== settings.w.kind || prev.b.kind !== settings.b.kind) {
      view.board.cancel();
      const players = playersOf(settings);
      log(`Now ${sidesText(players)}`);
      dispatch({ type: 'setPlayers', players });
    }
  }

  function render(): void {
    const active = activeSearch();
    const last = state.lastSearch;
    // The side to move's search, or the last decision while the board still shows the position it led to
    const boardSearch = active ?? (last && state.position.ply === last.root.ply + 1 ? last : null);
    const frame: Frame<P> = {
      state,
      orientation,
      boardSearch,
      // The eval bar keeps the most recent evaluation even once the board has moved on from it
      evalSearch: boardSearch ?? last,
      panels: { w: panelFrame('w', active), b: panelFrame('b', active) },
    };
    view.render(frame);
  }

  function activeSearch(): LastSearch<P> | null {
    if (state.turn.kind !== 'engine') return null;
    return currentUnplayed() ?? currentProgress(state);
  }

  function panelFrame(side: Side, active: LastSearch<P> | null): PanelFrame<P> {
    if (settings[side].kind !== 'engine') return { loadPercent: null, error: null, search: null, totalNodes: null };
    const status = state.engines[side];
    const running = side === state.position.sideToMove ? active : null;
    return {
      loadPercent: status.kind === 'loading' ? engines[side].loadPercent : null,
      error: status.kind === 'error' ? status.message : null,
      search: running ?? lastSearchBy(side),
      totalNodes: totalNodesBy(side, running),
    };
  }

  // Every node this side searched for the moves up to the shown position, plus the search still running
  function totalNodesBy(side: Side, running: LastSearch<P> | null): number | null {
    const searches = [...state.searches, running].filter((search) => search?.root.sideToMove === side);
    return searches.length === 0 ? null : searches.reduce((sum, search) => sum + search!.report.nodes, 0);
  }

  // So each panel keeps showing its own side's last search
  function lastSearchBy(side: Side): LastSearch<P> | null {
    const startSide = ui.rules.rewind(state.position, 0).sideToMove;
    for (let i = state.searches.length - 1; i >= 0; i--) {
      const mover = i % 2 === 0 ? startSide : other(startSide);
      if (mover === side && state.searches[i]) return state.searches[i]!;
    }
    return null;
  }
}

function playersOf(settings: GameSettings): Players {
  return { w: settings.w.kind, b: settings.b.kind };
}

function sidesText(players: Players): string {
  if (players.w === 'human' && players.b === 'human') return 'two players';
  if (players.w === 'engine' && players.b === 'engine') return 'engine plays both sides';
  return players.w === 'human' ? 'you play the first side' : 'you play the second side';
}

function randomSeed(): number {
  return crypto.getRandomValues(new Uint32Array(1))[0]!;
}
