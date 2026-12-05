import { MUZERO_EXPLORATION, hash32, type Side } from '../src/index.js';
import type { SearchParams } from '../src/engine/contract.js';
import {
  createGame,
  currentProgress,
  other,
  pendingRequest,
  reduce,
  type EngineReport,
  type GameEvent,
  type GameResult,
  type GameState,
  type LastSearch,
  type PlayerKind,
  type Players,
  type Position,
  type Rules,
} from './controller';
import { el, log } from './dom';
import { errorMessage, type EngineHost, type HostMessage, type PositionRequest } from './engine/host';
import { createWorkerHost } from './engine/worker-host';
import { DEVICES, GAMES, SEARCH_MODES, loadManifest, resolveEngine, type AppModel, type Device, type EngineChoice, type Game } from './models';
import { arrowMoves, percent, searchInfo, sideWdl, type SideWdl } from './report';
import {
  BATCH_SIZE_MAX,
  BATCH_SIZE_MIN,
  DEFAULT_SETTINGS,
  TIME_LIMIT_MAX,
  TIME_LIMIT_MIN,
  loadSettings,
  sanitizeSettings,
  saveSettings,
  type GameSettings,
  type PlayerSettings,
} from './settings';

// Each search's own node cap is an internal safety limit, not a user-facing budget: time limit is what the UI
// exposes. PMCTS pre-allocates its GPU tree to this capacity, so it needs a ceiling well under the default WebGPU
// storage buffer limit (128 MiB); PUCT's tree lives in JS heap and just needs to outlast any realistic time limit
const PMCTS_NODE_CAP = 20_000;
const MCTS_NODE_CAP = 1_000_000;

const HAS_WEBGPU = 'gpu' in navigator;
const TOP_MOVES_SHOWN = 6;
const SIDES: readonly Side[] = ['w', 'b'];
const KINDS: Readonly<Record<PlayerKind, string>> = { human: 'Human', engine: 'Engine' };

/** What the page needs from a game besides its rules: chess.ts and connect4.ts */
export interface GameUi<P extends Position> {
  readonly game: Game;
  readonly rules: Rules<P>;
  /** Names of the side that moves first ('w') and second ('b') */
  readonly sides: Readonly<Record<Side, string>>;
  /** Where every new game starts, when not the initial position */
  readonly start?: P;
  readonly flippable: boolean;
  request(position: P): PositionRequest;
  mountBoard(container: HTMLElement, onMove: (move: string) => void): GameBoard<P>;
  /** The game-over line; wins(side) is 'White wins', 'you win' or 'engine wins' */
  describe(result: GameResult<P>, wins: (side: Side) => string): string;
  /** The number of the game's first move */
  firstMoveNumber(position: P): number;
  readonly loader: {
    readonly summary: string;
    readonly placeholder: string;
    /** Throws with a readable message when text is not a game */
    parse(text: string): { readonly position: P; readonly labels: readonly string[] };
  };
}

export interface GameBoard<P extends Position> {
  /** bottom is the side drawn nearest the player, for boards that flip; search is whichever one currently applies to the board */
  draw(state: GameState<P>, canMove: boolean, bottom: Side, search: LastSearch<P> | null): void;
  /** Closes anything the board has open, like the promotion picker */
  cancel(): void;
}

// Tracks one side's worker: its loaded engine, the device it actually ended up on, and its model-download progress
interface Runtime<P extends Position> {
  readonly host: EngineHost;
  engine: EngineChoice | null;
  device: Device | null;
  loadPercent: number | null;
  /** A finished search not yet played, because this side's "Play Automatically" is off; cleared once played or superseded */
  pendingMove: { readonly requestId: number; readonly search: { readonly root: P; readonly report: EngineReport } } | null;
}

interface Panel {
  readonly card: HTMLElement;
  readonly movesCard: HTMLElement;
  readonly engineList: HTMLElement;
  readonly batchSizeInput: HTMLInputElement;
  readonly topMovesEl: HTMLElement;
  readonly nodesValueEl: HTMLElement;
  readonly npsValueEl: HTMLElement;
  setKind(kind: PlayerKind): void;
  syncInputs(config: PlayerSettings): void;
  setLoading(percent: number | null): void;
  setError(message: string | null): void;
}

const NEUTRAL_WDL: SideWdl = { w: 0.5, draw: 0, b: 0.5 };

// One page: the board, the game controls, and each side's own settings (human or engine, and that engine's model/device/time
// limit), which apply without leaving the game. The time limit and search mode apply from that side's next move; its engine
// and device reload that side's engine and keep the position
export function renderGame<P extends Position>(root: HTMLElement, ui: GameUi<P>): void {
  let settings = loadSettings(ui.game);
  if (!HAS_WEBGPU) settings = { w: { ...settings.w, device: 'cpu' }, b: { ...settings.b, device: 'cpu' } };
  let models: readonly AppModel[] = [];
  let manifestLoaded = false;
  let state = createGame(ui.rules, playersOf(settings), ui.start);
  let orientation: Side = 'w';
  let gameSeed = randomSeed();

  const runtimes: Readonly<Record<Side, Runtime<P>>> = {
    w: { host: createWorkerHost((message) => onHostMessage('w', message)), engine: null, device: null, loadPercent: null, pendingMove: null },
    b: { host: createWorkerHost((message) => onHostMessage('b', message)), engine: null, device: null, loadPercent: null, pendingMove: null },
  };

  const boardWrap = el('div', { class: 'board-wrap' });
  const evalBar = el('div', { class: 'eval-bar' });
  const boardRow = el('div', { class: 'board-row' }, evalBar, boardWrap);
  const moves = el('div', { class: 'moves' });
  const flipButton = button('Flip board', () => {
    board.cancel();
    orientation = other(orientation);
    render();
  });
  flipButton.hidden = !ui.flippable;
  const buttons = el('div', { class: 'buttons' }, button('New game', newGame), flipButton);

  const gameText = el('textarea', { name: 'game', rows: '6', spellcheck: 'false', placeholder: ui.loader.placeholder });
  const loadError = el('div', { class: 'error' });
  const loadBox = el(
    'details',
    { class: 'load' },
    el('summary', {}, ui.loader.summary),
    gameText,
    el('div', { class: 'row' }, button('Load', loadGame), loadError),
    el('p', { class: 'muted' }, 'Opens for two human players at the final position. Click a move or use ← and → to go to a position.'),
  );

  const modelStatus = el('div', { class: 'muted' });

  const panels: Readonly<Record<Side, Panel>> = {
    w: createPanel('w', settings.w),
    b: createPanel('b', settings.b),
  };

  // Order follows the board: whichever side is drawn at the top gets the top row, so flipping the board flips these too.
  // Each row pairs a side's controls with its top moves so the two stay on the same vertical
  const rowTop = el('div', { class: 'side-row' }, panels.w.card, panels.w.movesCard);
  const rowBottom = el('div', { class: 'side-row' }, panels.b.card, panels.b.movesCard);
  const playersColumn = el('div', { class: 'players' }, rowTop, rowBottom);
  const settingsForm = el(
    'form',
    { class: 'settings' },
    el('div', { class: 'row' }, modelStatus),
    playersColumn,
  );
  settingsForm.addEventListener('submit', (event) => event.preventDefault());
  settingsForm.addEventListener('change', () => {
    const prev = settings;
    settings = readSettings();
    panels.w.syncInputs(settings.w);
    panels.b.syncInputs(settings.b);
    saveSettings(ui.game, settings);
    let playersChanged = false;
    for (const side of SIDES) {
      const next = settings[side];
      const before = prev[side];
      if (next.kind !== before.kind) playersChanged = true;
      if (next.kind === 'engine' && (before.kind !== 'engine' || next.engineId !== before.engineId || next.device !== before.device)) {
        loadEngine(side);
      } else if (next.kind === 'human' && before.kind === 'engine') {
        teardownEngine(side);
      }
    }
    if (playersChanged) changePlayers();
    // Turning "Play Automatically" on while a finished move is waiting plays it right away, instead of waiting for the next dispatch
    for (const side of SIDES) if (settings[side].autoPlay) playPending(side);
    render();
  });

  root.replaceChildren(
    el(
      'div',
      { class: `game ${ui.game}` },
      el(
        'div',
        { class: 'board-column' },
        boardRow,
        buttons,
        moves,
        loadBox,
      ),
      settingsForm,
    ),
  );

  // Left takes back a move; right replays a take-back, if any; except while typing in a field
  document.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
    if (event.key === 'ArrowLeft') takeBack();
    else if (event.key === 'ArrowRight' && state.redo.length > 0) dispatch({ type: 'redo' });
    else return;
    event.preventDefault();
  });

  const board = ui.mountBoard(boardWrap, (move) => dispatch({ type: 'humanMove', move }));
  log(`Game started: ${sidesText(playersOf(settings))}, seed ${gameSeed}`);
  renderEngineChoices();
  render();
  void refreshModels();

  function dispatch(event: GameEvent<P>): void {
    const prev = state;
    state = reduce(state, event);
    if (state !== prev) runEffects(prev, state);
    render();
  }

  function runEffects(prev: GameState<P>, next: GameState<P>): void {
    const prevId = pendingRequest(prev.turn);
    const nextId = pendingRequest(next.turn);
    if (prevId !== null && prevId !== nextId) runtimes[prev.position.sideToMove].host.stop(prevId);
    if (nextId !== null && nextId !== prevId) {
      const side = next.position.sideToMove;
      runtimes[side].host.search(nextId, ui.request(next.position), searchParams(side, next), settings[side].search);
    }
    for (const side of SIDES) {
      if (prev.engines[side].kind === 'error' && next.engines[side].kind === 'loading') {
        const runtime = runtimes[side];
        if (runtime.engine) runtime.host.init(runtime.engine);
        else void refreshModels();
      }
    }
  }

  function searchParams(side: Side, next: GameState<P>): SearchParams {
    const cfg = settings[side];
    return {
      nodes: cfg.search === 'pmcts' ? PMCTS_NODE_CAP : MCTS_NODE_CAP,
      timeLimitMs: cfg.timeLimitSeconds * 1000,
      // TODO(Ethan): confirm these PUCT defaults (exploration schedule, unvisited Q)
      exploration: MUZERO_EXPLORATION,
      unvisitedValue: 0,
      seed: hash32(gameSeed + next.position.ply),
      batchSize: cfg.batchSize,
    };
  }

  // Loads the model a side's settings name, once models.json has loaded; falls back to the first model if it is gone
  function loadEngine(side: Side): void {
    if (!manifestLoaded) return;
    const cfg = settings[side];
    if (cfg.kind !== 'engine') return;
    const first = models[0];
    if (!first) {
      dispatch({ type: 'engineError', side, message: `No ${GAMES[ui.game]} models in models.json; see the README` });
      return;
    }
    let next = resolveEngine(cfg.engineId, models, cfg.device);
    if (!next) {
      if (cfg.engineId !== DEFAULT_SETTINGS[side].engineId) {
        log(`${ui.sides[side]}: model ${cfg.engineId} is not in models.json; using ${first.name}`, 'error');
      }
      settings = { ...settings, [side]: { ...cfg, engineId: first.id } };
      renderEngineChoices();
      next = resolveEngine(first.id, models, cfg.device)!;
    }
    const runtime = runtimes[side];
    if (runtime.engine && engineKey(runtime.engine) === engineKey(next)) return;
    runtime.engine = next;
    log(`${ui.sides[side]} engine: ${next.model.name} on the ${next.device.toUpperCase()}`);
    runtime.host.init(next);
  }

  // Frees a side's worker and model once it no longer needs one
  function teardownEngine(side: Side): void {
    const runtime = runtimes[side];
    runtime.engine = null;
    runtime.device = null;
    runtime.loadPercent = null;
    runtime.pendingMove = null;
    runtime.host.dispose();
  }

  // Plays a side's waiting move, if it still has one for the request the turn is currently waiting on
  function playPending(side: Side): void {
    const pending = pendingMoveFor(side);
    if (!pending) return;
    runtimes[side].pendingMove = null;
    dispatch({ type: 'engineMove', requestId: pending.requestId, report: pending.search.report });
  }

  function changePlayers(): void {
    board.cancel();
    const players = playersOf(settings);
    log(`Now ${sidesText(players)}`);
    dispatch({ type: 'setPlayers', players });
  }

  // sanitizeSettings clamps a typed time limit into range and keeps the previous one for an empty or invalid entry
  function readSettings(): GameSettings {
    const data = new FormData(settingsForm);
    return sanitizeSettings({ w: readPlayer(data, 'w'), b: readPlayer(data, 'b') });
  }

  function readPlayer(data: FormData, side: Side): unknown {
    const cfg = settings[side];
    const timeLimitSeconds = data.get(`timeLimitSeconds-${side}`);
    const batchSize = data.get(`batchSize-${side}`);
    return {
      kind: data.get(`kind-${side}`) ?? cfg.kind,
      engineId: String(data.get(`engine-${side}`) ?? cfg.engineId),
      timeLimitSeconds: timeLimitSeconds === null || timeLimitSeconds === '' ? cfg.timeLimitSeconds : Number(timeLimitSeconds),
      batchSize: batchSize === null || batchSize === '' ? cfg.batchSize : Number(batchSize),
      device: data.get(`device-${side}`) ?? cfg.device,
      search: data.get(`search-${side}`) ?? cfg.search,
      autoPlay: data.get(`autoPlay-${side}`) !== null,
    };
  }

  function renderEngineChoices(): void {
    const options = models.map((model): [string, string] => [model.id, model.name]);
    for (const side of SIDES) {
      const cfg = settings[side];
      const checked = options.some(([id]) => id === cfg.engineId) ? cfg.engineId : options[0]?.[0];
      panels[side].engineList.replaceChildren(
        ...options.map(([id, label]) => el('label', {}, el('input', { type: 'radio', name: `engine-${side}`, value: id, checked: id === checked }), label)),
      );
    }
  }

  async function refreshModels(): Promise<void> {
    modelStatus.replaceChildren('Loading models.json…');
    try {
      models = (await loadManifest()).filter((model) => model.game === ui.game);
      modelStatus.replaceChildren(models.length === 0 ? `No ${GAMES[ui.game]} models listed in models.json yet.` : '');
    } catch (error) {
      models = [];
      const message = errorMessage(error);
      log(`Could not load models: ${message}`, 'error');
      modelStatus.replaceChildren(el('span', { class: 'error' }, `Could not load models: ${message}`));
    }
    manifestLoaded = true;
    renderEngineChoices();
    loadEngine('w');
    loadEngine('b');
    render();
  }

  function onHostMessage(side: Side, message: HostMessage): void {
    const runtime = runtimes[side];
    switch (message.type) {
      case 'log':
        log(`${ui.sides[side]}: ${message.message}`);
        break;
      case 'loading':
        runtime.loadPercent = null;
        runtime.device = null;
        dispatch({ type: 'engineLoading', side });
        break;
      case 'loadProgress':
        runtime.loadPercent = message.total > 0 ? Math.min(100, Math.floor((100 * message.loaded) / message.total)) : null;
        render();
        break;
      case 'ready':
        runtime.loadPercent = null;
        runtime.device = message.device;
        log(`${ui.sides[side]} engine ready, network on the ${message.device.toUpperCase()}`);
        dispatch({ type: 'engineReady', side });
        break;
      case 'error':
        log(`${ui.sides[side]} engine error: ${message.message}`, 'error');
        dispatch(
          message.requestId === undefined
            ? { type: 'engineError', side, message: message.message }
            : { type: 'engineError', side, message: message.message, requestId: message.requestId },
        );
        break;
      case 'result': {
        const { move, nodes, timeMs } = message.report;
        if (settings[side].autoPlay) {
          log(`${ui.sides[side]} plays ${move} (${nodes} nodes, ${timeMs.toFixed(0)} ms)`);
          dispatch({ type: 'engineMove', requestId: message.requestId, report: message.report });
        } else {
          log(`${ui.sides[side]} ready to play ${move} (${nodes} nodes, ${timeMs.toFixed(0)} ms)`);
          runtime.pendingMove = { requestId: message.requestId, search: { root: state.position, report: message.report } };
          render();
        }
        break;
      }
      case 'progress':
        dispatch({ type: 'engineProgress', requestId: message.requestId, report: message.report });
        break;
    }
  }

  function takeBack(): void {
    board.cancel();
    dispatch({ type: 'undo' });
  }

  function newGame(): void {
    board.cancel();
    gameSeed = randomSeed();
    const players = playersOf(settings);
    log(`New game: ${sidesText(players)}, seed ${gameSeed}`);
    dispatch(ui.start ? { type: 'newGame', players, start: ui.start } : { type: 'newGame', players });
  }

  function loadGame(): void {
    let loaded;
    try {
      loaded = ui.loader.parse(gameText.value);
    } catch (error) {
      loadError.textContent = errorMessage(error);
      return;
    }
    board.cancel();
    loadError.textContent = '';
    gameSeed = randomSeed();
    if (settings.w.kind !== 'human' || settings.b.kind !== 'human') {
      const prev = settings;
      settings = { w: { ...settings.w, kind: 'human' }, b: { ...settings.b, kind: 'human' } };
      saveSettings(ui.game, settings);
      panels.w.setKind('human');
      panels.b.setKind('human');
      for (const side of SIDES) if (prev[side].kind === 'engine') teardownEngine(side);
      changePlayers();
    }
    log(`Loaded ${loaded.labels.length} plies, now at ${loaded.position}`);
    dispatch({ type: 'loadGame', position: loaded.position, labels: loaded.labels });
  }

  // The search currently relevant to the board: the side to move's unplayed result, its still-running search, or its
  // last decision while that decision still applies to the position on the board
  function currentBoardSearch(): LastSearch<P> | null {
    const side = state.position.sideToMove;
    const pending = state.turn.kind === 'engine' ? pendingMoveFor(side) : null;
    const live = !pending && state.turn.kind === 'engine' ? currentProgress(state) : null;
    const lastPly = state.lastSearch && state.position.ply === state.lastSearch.root.ply + 1 ? state.lastSearch : null;
    return pending?.search ?? live ?? lastPly;
  }

  function render(): void {
    const boardSearch = currentBoardSearch();
    board.draw(state, state.turn.kind !== 'over', orientation, boardSearch);
    renderEvalBar(boardSearch ?? state.lastSearch);

    const top = other(orientation);
    if (rowTop.firstElementChild !== panels[top].card) {
      rowTop.replaceChildren(panels[top].card, panels[top].movesCard);
      rowBottom.replaceChildren(panels[orientation].card, panels[orientation].movesCard);
    }

    for (const side of SIDES) renderPanel(side);

    // A chess game started from a FEN may begin with Black to move and a later move number
    const start = ui.rules.rewind(state.position, 0);
    const offset = start.sideToMove === 'b' ? 1 : 0;
    const firstNumber = ui.firstMoveNumber(start);
    // Moves taken back but not replayed stay listed after the current one; clicking a move goes to the position after it
    const all = [...state.labels, ...[...state.redo].reverse().flat().map((ply) => ply.label)];
    const cells: HTMLElement[] = [];
    if (offset && all.length > 0) cells.push(el('span', { class: 'num' }, `${firstNumber}.`), el('span', {}, '…'));
    all.forEach((label, ply) => {
      const index = ply + offset;
      if (index % 2 === 0) cells.push(el('span', { class: 'num' }, `${firstNumber + index / 2}.`));
      const cell = el('button', { type: 'button', class: ply === state.labels.length - 1 ? 'move current' : ply >= state.labels.length ? 'move future' : 'move' }, label);
      cell.addEventListener('click', () => {
        board.cancel();
        dispatch({ type: 'goto', ply: ply + 1 });
      });
      cells.push(cell);
    });
    moves.replaceChildren(...cells);
    const current = moves.querySelector<HTMLElement>('.current');
    moves.scrollTop = current ? current.offsetTop - moves.clientHeight / 2 : 0;
  }

  // A single eval bar next to the board, like chess.com/lichess: filled from whichever side's engine searched
  // most recently, so it always reflects the position currently on the board. Flips with the board's orientation.
  function renderEvalBar(search: LastSearch<P> | null): void {
    const wdl = search?.report.rootWdl ? sideWdl(search.report.rootWdl, search.root.sideToMove) : NEUTRAL_WDL;
    const top = other(orientation);
    const order = top === 'w' ? (['w', 'draw', 'b'] as const) : (['b', 'draw', 'w'] as const);
    evalBar.replaceChildren(
      ...order.map((kind) => {
        const segment = el('span', { class: kind });
        segment.style.height = `${wdl[kind] * 100}%`;
        return segment;
      }),
    );
    evalBar.title = search ? `${ui.sides.w} ${percent(wdl.w)} · Draw ${percent(wdl.draw)} · ${ui.sides.b} ${percent(wdl.b)}` : 'No evaluation yet';
  }

  function renderPanel(side: Side): void {
    const panel = panels[side];
    const cfg = settings[side];
    panel.batchSizeInput.disabled = cfg.search !== 'mcts';
    panel.setLoading(cfg.kind === 'engine' && state.engines[side].kind === 'loading' ? runtimes[side].loadPercent : null);
    const engineStatus = state.engines[side];
    panel.setError(cfg.kind === 'engine' && engineStatus.kind === 'error' ? engineStatus.message : null);
    if (cfg.kind !== 'engine') {
      panel.topMovesEl.replaceChildren(el('p', { class: 'muted' }, 'No move yet.'));
      panel.nodesValueEl.textContent = '–';
      panel.npsValueEl.textContent = '–';
      return;
    }
    const pending = state.turn.kind === 'engine' && state.position.sideToMove === side ? pendingMoveFor(side) : null;
    const live = !pending && state.turn.kind === 'engine' && state.position.sideToMove === side ? currentProgress(state) : null;
    const last = pending?.search ?? live ?? lastSearchFor(side);
    if (!last) {
      panel.topMovesEl.replaceChildren(el('p', { class: 'muted' }, 'No move yet.'));
      panel.nodesValueEl.textContent = '–';
      panel.npsValueEl.textContent = '–';
      return;
    }
    const info = searchInfo(ui.rules, last, TOP_MOVES_SHOWN);
    panel.topMovesEl.replaceChildren(info.table);
    panel.nodesValueEl.textContent = info.nodes.toLocaleString();
    panel.npsValueEl.textContent = info.nps === null ? '–' : Math.round(info.nps).toLocaleString();
  }

  // The most recent search behind a ply played by `side`, for comparing e.g. a CPU side against a GPU side
  function lastSearchFor(side: Side): LastSearch<P> | null {
    const startSide = ui.rules.rewind(state.position, 0).sideToMove;
    for (let i = state.searches.length - 1; i >= 0; i--) {
      const mover = i % 2 === 0 ? startSide : other(startSide);
      if (mover === side && state.searches[i]) return state.searches[i]!;
    }
    return null;
  }

  // A side's finished-but-unplayed search, if it still has one for the request the turn is currently waiting on
  function pendingMoveFor(side: Side): Runtime<P>['pendingMove'] {
    const pending = runtimes[side].pendingMove;
    return pending && pendingRequest(state.turn) === pending.requestId ? pending : null;
  }

  function createPanel(side: Side, cfg: PlayerSettings): Panel {
    const engineList = el('div', { class: 'choices' });
    const timeLimitInput = el('input', {
      id: `timeLimitSeconds-${side}`,
      name: `timeLimitSeconds-${side}`,
      type: 'number',
      min: String(TIME_LIMIT_MIN),
      max: String(TIME_LIMIT_MAX),
      step: '1',
      value: String(cfg.timeLimitSeconds),
    });
    const batchSizeInput = el('input', {
      id: `batchSize-${side}`,
      name: `batchSize-${side}`,
      type: 'number',
      min: String(BATCH_SIZE_MIN),
      max: String(BATCH_SIZE_MAX),
      step: '1',
      value: String(cfg.batchSize),
    });
    const deviceRadios = radios(`device-${side}`, DEVICES, cfg.device);
    if (!HAS_WEBGPU) deviceRadios[1]!.querySelector('input')!.disabled = true;
    const searchRadios = radios(`search-${side}`, SEARCH_MODES, cfg.search);
    const kindRadios = radios(`kind-${side}`, KINDS, cfg.kind);
    const autoPlayInput = el('input', { id: `autoPlay-${side}`, name: `autoPlay-${side}`, type: 'checkbox', checked: cfg.autoPlay });
    const topMovesEl = el('div', {});
    const nodesValueEl = el('span', { class: 'nodes-value' }, '–');
    const npsValueEl = el('span', { class: 'nps-value' }, '–');
    const npsStat = el(
      'div',
      { class: 'nps-stat', title: 'Node count and search speed of the last move' },
      nodesValueEl,
      ' nodes · ',
      npsValueEl,
      ' nodes/s',
    );
    const loadingEl = el('span', { class: 'muted' }, '');

    const configRow = el(
      'div',
      { class: 'config-row' },
      el('div', { class: 'col' }, el('h4', {}, 'Engine'), el('div', { class: 'choices' }, ...kindRadios), engineList),
      el(
        'div',
        { class: 'col' },
        el('h4', {}, 'Search'),
        el('div', { class: 'choices-row' }, el('div', { class: 'choices' }, ...deviceRadios), el('div', { class: 'choices' }, ...searchRadios)),
        HAS_WEBGPU ? '' : el('p', { class: 'muted' }, 'WebGPU is not available in this browser'),
        el('div', { class: 'field-row' }, el('label', { class: 'field' }, 'Batch size', batchSizeInput)),
      ),
      el(
        'div',
        { class: 'col' },
        el('h4', {}, 'Time Limit'),
        el('div', { class: 'field-row' }, el('label', { class: 'field' }, 'Seconds', timeLimitInput)),
      ),
    );

    const errorEl = el('span', { class: 'error' }, '');
    const errorRow = el('div', { class: 'row', hidden: true }, errorEl);

    const header = el(
      'div',
      { class: 'player-header' },
      el('h3', {}, ui.sides[side]),
      loadingEl,
      el(
        'div',
        { class: 'header-right' },
        npsStat,
        el(
          'label',
          { class: 'autoplay', title: 'Play this side’s move on the board as soon as the engine finds one; uncheck to review it first' },
          autoPlayInput,
          'Play Automatically',
        ),
      ),
    );
    const card = el('div', { class: 'player engine-card' }, header, configRow, errorRow);
    const movesCard = el(
      'div',
      { class: 'player moves-card' },
      el('div', { class: 'player-header' }, el('h3', {}, 'Top Moves')),
      topMovesEl,
    );

    return {
      card,
      movesCard,
      engineList,
      batchSizeInput,
      topMovesEl,
      nodesValueEl,
      npsValueEl,
      setKind(kind) {
        for (const label of kindRadios) {
          const input = label.querySelector('input')!;
          input.checked = input.value === kind;
        }
      },
      syncInputs(config) {
        timeLimitInput.value = String(config.timeLimitSeconds);
        batchSizeInput.value = String(config.batchSize);
        autoPlayInput.checked = config.autoPlay;
      },
      setLoading(pct) {
        loadingEl.textContent = pct === null ? '' : `downloading model ${pct}%`;
      },
      setError(message) {
        errorRow.hidden = message === null;
        errorEl.textContent = message ?? '';
      },
    };
  }
}

function playersOf(settings: GameSettings): Players {
  return { w: settings.w.kind, b: settings.b.kind };
}

function radios<T extends string>(name: string, options: Readonly<Record<T, string>>, checked: T): HTMLLabelElement[] {
  return Object.entries<string>(options).map(([value, label]) => el('label', {}, el('input', { type: 'radio', name, value, checked: checked === value }), label));
}

function engineKey(engine: EngineChoice): string {
  return `${engine.model.id}:${engine.device}`;
}

function sidesText(players: Players): string {
  if (players.w === 'human' && players.b === 'human') return 'two players';
  if (players.w === 'engine' && players.b === 'engine') return 'engine plays both sides';
  return players.w === 'human' ? 'you play the first side' : 'you play the second side';
}

function randomSeed(): number {
  return crypto.getRandomValues(new Uint32Array(1))[0]!;
}

function button(label: string, onClick: () => void): HTMLButtonElement {
  const node = el('button', { type: 'button' }, label);
  node.addEventListener('click', onClick);
  return node;
}
