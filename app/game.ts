import { MUZERO_EXPLORATION, hash32, type Side } from '../src/index.js';
import type { SearchParams } from '../src/engine/contract.js';
import { createGame, currentAnalysis, other, pendingRequest, reduce, type GameEvent, type GameResult, type GameState, type Position, type Rules, type Sides } from './controller';
import { el, log } from './dom';
import { errorMessage, type EngineHost, type HostMessage, type PositionRequest } from './engine/host';
import { clearModelCache, isModelCached } from './engine/model-cache';
import { createWorkerHost } from './engine/worker-host';
import { DEVICES, GAMES, SEARCH_MODES, absoluteModelUrl, loadManifest, resolveEngine, type AppModel, type Device, type EngineChoice, type Game } from './models';
import { engineInfo } from './report';
import { DEFAULT_SETTINGS, LIMITS, SIDES, loadSettings, sanitizeSettings, saveSettings, type GameSettings, type NumberSetting } from './settings';

const HAS_WEBGPU = 'gpu' in navigator;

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
  /** bottom is the side drawn nearest the player, for boards that flip */
  draw(state: GameState<P>, canMove: boolean, bottom: Side): void;
  /** Closes anything the board has open, like the promotion picker */
  cancel(): void;
}

// One page: the board, the game controls and engine stats, and the settings, which apply without leaving the game
// Nodes and the search mode apply from the engine's next move; engine and device reload the engine and keep the position
export function renderGame<P extends Position>(root: HTMLElement, ui: GameUi<P>): void {
  let settings = loadSettings(ui.game);
  if (!HAS_WEBGPU) settings = { ...settings, device: 'cpu' };
  let models: readonly AppModel[] = [];
  let manifestLoaded = false;
  let cachedIds = new Set<string>();
  let engine: EngineChoice | null = null;
  let state = createGame(ui.rules, pickSide(settings), ui.start);
  let orientation: Side = orientationFor(state.human, 'w');
  let gameSeed = randomSeed();
  let loadPercent: number | null = null;
  let device: Device | null = null;

  const boardWrap = el('div', { class: 'board-wrap' });
  const status = el('div', { class: 'status' });
  const moves = el('div', { class: 'moves' });
  const retryButton = button('Retry', () => dispatch({ type: 'retry' }));
  const nextButton = button('Next move', () => dispatch({ type: 'step' }));
  nextButton.title = 'Right arrow';
  const flipButton = button('Flip board', () => {
    board.cancel();
    orientation = other(orientation);
    render();
  });
  flipButton.hidden = !ui.flippable;
  const buttons = el('div', { class: 'buttons' }, nextButton, button('New game', newGame), flipButton);
  const info = el('section', { class: 'engine-info' });

  const gameText = el('textarea', { name: 'game', rows: '6', spellcheck: 'false', placeholder: ui.loader.placeholder });
  const loadError = el('div', { class: 'error' });
  const loadBox = el(
    'details',
    { class: 'load' },
    el('summary', {}, ui.loader.summary),
    gameText,
    el('div', { class: 'row' }, button('Load', loadGame), loadError),
    el('p', { class: 'muted' }, 'Opens in Analysis at the final position. Click a move or use ← and → to go to a position.'),
  );

  const engineList = el('div', { class: 'choices' });
  const modelStatus = el('div', { class: 'muted' });
  const clearCacheButton = el('button', { type: 'button', hidden: true }, 'Clear cached models');
  clearCacheButton.addEventListener('click', () => {
    void clearModelCache().then(() => {
      log('Cleared cached models');
      return refreshCached();
    });
  });
  const numberInput = (name: NumberSetting) =>
    el('input', { id: name, name, type: 'number', min: String(LIMITS[name].min), max: String(LIMITS[name].max), step: '1', value: String(settings[name]) });
  const nodesInput = numberInput('nodes');
  const timeLimitInput = numberInput('timeLimitSeconds');
  const batchSizeInput = numberInput('batchSize');
  const radios = <T extends string>(name: string, options: Readonly<Record<T, string>>, checked: T) =>
    Object.entries<string>(options).map(([value, label]) => el('label', {}, el('input', { type: 'radio', name, value, checked: checked === value }), label));
  const deviceRadios = radios('device', DEVICES, settings.device);
  if (!HAS_WEBGPU) deviceRadios[1]!.querySelector('input')!.disabled = true;
  const searchRadios = radios('search', SEARCH_MODES, settings.search);
  const sideNames = { ...SIDES, w: ui.sides.w, b: ui.sides.b };
  const settingsForm = el(
    'form',
    { class: 'settings' },
    el('fieldset', {}, el('legend', {}, 'Engine'), engineList, modelStatus, clearCacheButton),
    el('fieldset', {}, el('legend', {}, 'Network runs on'), el('div', { class: 'choices' }, ...deviceRadios), HAS_WEBGPU ? '' : el('p', { class: 'muted' }, 'WebGPU is not available in this browser')),
    el('fieldset', {}, el('legend', {}, 'Move choice'), el('div', { class: 'choices' }, ...searchRadios)),
    el(
      'fieldset',
      {},
      el('legend', {}, 'Search budget'),
      el(
        'div',
        { class: 'choices' },
        el('label', {}, 'Nodes ', nodesInput),
        el('label', {}, 'Time limit ', timeLimitInput),
        el('label', {}, 'Batch size ', batchSizeInput),
      ),
    ),
    el('fieldset', {}, el('legend', {}, 'Play as'), el('div', { class: 'choices' }, ...radios('side', sideNames, settings.side))),
  );
  settingsForm.addEventListener('submit', (event) => event.preventDefault());
  settingsForm.addEventListener('change', () => {
    const prev = settings;
    settings = readSettings();
    nodesInput.value = String(settings.nodes);
    timeLimitInput.value = String(settings.timeLimitSeconds);
    batchSizeInput.value = String(settings.batchSize);
    saveSettings(ui.game, settings);
    if (settings.engineId !== prev.engineId || settings.device !== prev.device) loadEngine();
    if (settings.side !== prev.side) changeSide();
    if (settings.search !== prev.search) {
      log(`Move choice: ${SEARCH_MODES[settings.search]}, from the next engine move`);
    }
    if (
      settings.nodes !== prev.nodes ||
      settings.timeLimitSeconds !== prev.timeLimitSeconds ||
      settings.batchSize !== prev.batchSize ||
      settings.search !== prev.search
    ) {
      dispatch({ type: 'reanalyse' });
    }
    render();
  });

  root.replaceChildren(
    el(
      'div',
      { class: `game ${ui.game}` },
      boardWrap,
      el(
        'aside',
        { class: 'panel' },
        el('a', { class: 'back', href: location.pathname }, '← Games'),
        el('div', { class: 'row' }, status, retryButton),
        buttons,
        loadBox,
        info,
        moves,
      ),
      settingsForm,
    ),
  );

  // Left takes back a move; right replays a take-back, or else plays the engine's next move; except while typing in a field
  document.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
    if (event.key === 'ArrowLeft') takeBack();
    else if (event.key === 'ArrowRight') dispatch({ type: state.redo.length > 0 ? 'redo' : 'step' });
    else return;
    event.preventDefault();
  });

  const board = ui.mountBoard(boardWrap, (move) => dispatch({ type: 'humanMove', move }));
  const host: EngineHost = createWorkerHost(onHostMessage);
  log(`Game started: ${sidesText(state.human)}, seed ${gameSeed}`);
  renderEngines();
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
    if (prevId !== null && prevId !== nextId) host.stop(prevId);
    if (nextId !== null && nextId !== prevId) host.search(nextId, ui.request(next.position), searchParams(next), settings.search);
    if (prev.engine.kind === 'error' && next.engine.kind === 'loading') {
      if (engine) host.init(engine);
      else void refreshModels();
    }
  }

  function searchParams(next: GameState<P>): SearchParams {
    return {
      nodes: settings.nodes,
      // 0 means no time limit; exactOptionalPropertyTypes requires omitting the key rather than passing undefined
      ...(settings.timeLimitSeconds > 0 ? { timeLimitMs: settings.timeLimitSeconds * 1000 } : {}),
      // TODO(Ethan): confirm these PUCT defaults (exploration schedule, unvisited Q)
      exploration: MUZERO_EXPLORATION,
      unvisitedValue: 0,
      seed: hash32(gameSeed + next.position.ply),
      batchSize: settings.batchSize,
    };
  }

  // Loads the model the settings name, once models.json has loaded; falls back to the first model if it is gone
  function loadEngine(): void {
    if (!manifestLoaded) return;
    const first = models[0];
    if (!first) {
      dispatch({ type: 'engineError', message: `No ${GAMES[ui.game]} models in models.json; see the README` });
      return;
    }
    let next = resolveEngine(settings.engineId, models, settings.device);
    if (!next) {
      if (settings.engineId !== DEFAULT_SETTINGS.engineId) log(`Model ${settings.engineId} is not in models.json; using ${first.name}`, 'error');
      settings = { ...settings, engineId: first.id };
      next = resolveEngine(first.id, models, settings.device)!;
    }
    if (engine && engineKey(engine) === engineKey(next)) return;
    engine = next;
    log(`Engine: ${engine.model.name} on the ${engine.device.toUpperCase()}`);
    host.init(engine);
  }

  function changeSide(): void {
    board.cancel();
    const human = pickSide(settings);
    orientation = orientationFor(human, orientation);
    log(`Now ${sidesText(human)}`);
    dispatch({ type: 'setHuman', human });
  }

  // sanitizeSettings clamps typed numbers into range; an empty or invalid entry keeps the previous value
  function readSettings(): GameSettings {
    const data = new FormData(settingsForm);
    const number = (name: NumberSetting) => {
      const value = data.get(name);
      return value === null || value === '' ? settings[name] : Number(value);
    };
    return sanitizeSettings({
      engineId: String(data.get('engine') ?? settings.engineId),
      side: data.get('side') ?? settings.side,
      nodes: number('nodes'),
      timeLimitSeconds: number('timeLimitSeconds'),
      batchSize: number('batchSize'),
      device: data.get('device') ?? settings.device,
      search: data.get('search') ?? settings.search,
    });
  }

  function renderEngines(): void {
    const options = models.map((model): [string, string] => [
      model.id,
      `${model.name} · ${formatMegabytes(model.bytes)}${cachedIds.has(model.id) ? ' · cached' : ''}`,
    ]);
    clearCacheButton.hidden = models.length === 0;
    const checked = options.some(([id]) => id === settings.engineId) ? settings.engineId : options[0]?.[0];
    engineList.replaceChildren(
      ...options.map(([id, label]) => el('label', {}, el('input', { type: 'radio', name: 'engine', value: id, checked: id === checked }), label)),
    );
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
      const retry = el('button', { type: 'button' }, 'Retry');
      retry.addEventListener('click', () => void refreshModels());
      modelStatus.replaceChildren(el('span', { class: 'error' }, `Could not load models: ${message} `), retry);
    }
    manifestLoaded = true;
    renderEngines();
    loadEngine();
    render();
    await refreshCached();
  }

  async function refreshCached(): Promise<void> {
    const flags = await Promise.all(models.map((model) => isModelCached(absoluteModelUrl(model))));
    cachedIds = new Set(models.filter((_, i) => flags[i]).map((model) => model.id));
    renderEngines();
  }

  function onHostMessage(message: HostMessage): void {
    switch (message.type) {
      case 'log':
        log(message.message);
        break;
      case 'loading':
        loadPercent = null;
        device = null;
        dispatch({ type: 'engineLoading' });
        break;
      case 'loadProgress':
        loadPercent = message.total > 0 ? Math.min(100, Math.floor((100 * message.loaded) / message.total)) : null;
        render();
        break;
      case 'ready':
        loadPercent = null;
        device = message.device;
        log(device === null ? 'Engine ready' : `Engine ready, network on the ${device.toUpperCase()}`);
        dispatch({ type: 'engineReady' });
        break;
      case 'error':
        log(`Engine error: ${message.message}`, 'error');
        dispatch(
          message.requestId === undefined
            ? { type: 'engineError', message: message.message }
            : { type: 'engineError', message: message.message, requestId: message.requestId },
        );
        break;
      case 'result': {
        const { move, nodes, timeMs } = message.report;
        log(`${state.turn.kind === 'analysis' ? 'Engine prefers' : 'Engine plays'} ${move} (${nodes} nodes, ${timeMs.toFixed(0)} ms)`);
        dispatch({ type: 'engineMove', requestId: message.requestId, report: message.report });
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
    const human = pickSide(settings);
    orientation = orientationFor(human, 'w');
    log(`New game: ${sidesText(human)}, seed ${gameSeed}`);
    dispatch(ui.start ? { type: 'newGame', human, start: ui.start } : { type: 'newGame', human });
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
    if (settings.side !== 'analysis') {
      settings = { ...settings, side: 'analysis' };
      saveSettings(ui.game, settings);
      settingsForm.querySelector<HTMLInputElement>('input[name="side"][value="analysis"]')!.checked = true;
      changeSide();
    }
    log(`Loaded ${loaded.labels.length} plies, now at ${loaded.position}`);
    dispatch({ type: 'loadGame', position: loaded.position, labels: loaded.labels });
  }

  function render(): void {
    board.draw(state, state.turn.kind === 'human' || state.turn.kind === 'analysis', orientation);
    status.textContent = statusText(state, loadPercent);
    retryButton.hidden = state.engine.kind !== 'error';
    nextButton.hidden = state.human !== null;
    nextButton.disabled = state.turn.kind !== 'paused';
    const heading = engine ? `${engine.model.name}${device === null ? '' : ` · ${device.toUpperCase()}`}` : 'Engine';
    info.replaceChildren(el('h3', {}, heading), ...engineInfo(state, ui.sides));

    // Batch size only matters to MCTS
    batchSizeInput.disabled = settings.search !== 'mcts';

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

  function statusText(state: GameState<P>, loadPercent: number | null): string {
    if (state.turn.kind === 'over') return describeResult(state.turn.result, state.human);
    if (state.engine.kind === 'error') return `Engine error: ${state.engine.message}`;
    const loading = loadPercent === null ? 'engine loading…' : `downloading model ${loadPercent}%`;
    if (state.turn.kind === 'human') return state.engine.kind === 'loading' ? `Your move (${loading})` : 'Your move';
    if (state.turn.kind === 'analysis') {
      const toMove = `Analysis, ${ui.sides[state.position.sideToMove]} to move`;
      if (state.engine.kind === 'loading') return `${toMove} (${loading})`;
      return currentAnalysis(state) ? toMove : `${toMove}, analysing…`;
    }
    if (state.turn.kind === 'paused') {
      const toMove = `${ui.sides[state.position.sideToMove]} to move, press Next move`;
      return state.engine.kind === 'loading' ? `${toMove} (${loading})` : toMove;
    }
    return state.engine.kind === 'loading' ? `${loading[0]!.toUpperCase()}${loading.slice(1)}` : 'Engine thinking…';
  }

  function describeResult(result: GameResult<P>, human: Sides): string {
    return ui.describe(result, (side) => (human === null || human === 'both' ? `${ui.sides[side]} wins` : side === human ? 'you win' : 'engine wins'));
  }

  function sidesText(human: Sides): string {
    if (human === 'both') return 'analysis, you move both sides';
    return human === null ? 'engine plays both sides' : `you play ${ui.sides[human]}`;
  }
}

function engineKey(engine: EngineChoice): string {
  return `${engine.model.id}:${engine.device}`;
}

function formatMegabytes(bytes: number): string {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

function pickSide(settings: GameSettings): Sides {
  if (settings.side === 'engine') return null;
  if (settings.side === 'analysis') return 'both';
  if (settings.side !== 'random') return settings.side;
  return Math.random() < 0.5 ? 'w' : 'b';
}

// Analysis keeps the board the way it was turned
function orientationFor(human: Sides, current: Side): Side {
  if (human === 'both') return current;
  return human ?? 'w';
}

function randomSeed(): number {
  return crypto.getRandomValues(new Uint32Array(1))[0]!;
}

function button(label: string, onClick: () => void): HTMLButtonElement {
  const node = el('button', { type: 'button' }, label);
  node.addEventListener('click', onClick);
  return node;
}
