import { MUZERO_EXPLORATION, hash32, opponent, type ChessState, type Color } from '../src/index.js';
import type { ModelEntry, SearchParams } from '../src/engine/contract.js';
import { createBoard, drawArrows, drawBoard, type Key } from './board';
import { createGame, currentAnalysis, pendingRequest, reduce, resultScore, type GameEvent, type GameResult, type GameState, type LastSearch, type Sides } from './controller';
import { el } from './dom';
import { errorMessage, type EngineHost, type HostMessage } from './engine/host';
import { clearModelCache, isModelCached } from './engine/model-cache';
import { createWorkerHost } from './engine/worker-host';
import { log } from './log';
import { absoluteModelUrl, engineName, loadManifest, resolveEngine, type Device, type EngineChoice, type SearchMode } from './models';
import { parseGame } from './pgn';
import { openPromotionPicker } from './promotion';
import { arrowMoves, nodesPerSecond, sanOf, topMoves, wdlForWhite, type WhiteWdl } from './report';
import {
  BATCH_SIZE_MAX,
  BATCH_SIZE_MIN,
  DEFAULT_SETTINGS,
  NODES_MAX,
  NODES_MIN,
  TIME_LIMIT_MAX,
  TIME_LIMIT_MIN,
  loadSettings,
  sanitizeSettings,
  saveSettings,
  type GameSettings,
  type SideChoice,
} from './settings';

const DEVICES: readonly [Device, string][] = [
  ['cpu', 'CPU (WebAssembly)'],
  ['gpu', 'GPU (WebGPU)'],
];
const HAS_WEBGPU = 'gpu' in navigator;
const TOP_MOVES_SHOWN = 16;

const SEARCH_MODES: readonly [SearchMode, string][] = [
  ['mcts', 'MCTS'],
  ['pmcts', 'PMCTS'],
];

const SIDES: readonly [SideChoice, string][] = [
  ['w', 'White'],
  ['b', 'Black'],
  ['random', 'Random'],
  ['engine', 'Engine vs engine'],
  ['analysis', 'Analysis (move both sides)'],
];

// One page: the board, the game controls and engine stats, and the settings, which apply without leaving the game
// Nodes and the search mode apply from the engine's next move; engine and device reload the engine and keep the position
export function renderGame(root: HTMLElement, start?: ChessState): void {
  let settings = loadSettings();
  if (!HAS_WEBGPU) settings = { ...settings, device: 'cpu' };
  let models: readonly ModelEntry[] = [];
  let manifestLoaded = false;
  let cachedIds = new Set<string>();
  let engine: EngineChoice | null = null;
  let state = createGame(pickSide(settings), start);
  let orientation: Color = orientationFor(state.human, 'w');
  let gameSeed = randomSeed();
  let cancelPromotion: (() => void) | null = null;
  let loadPercent: number | null = null;
  let device: Device | null = null;

  const boardEl = el('div', { class: 'board' });
  const boardWrap = el('div', { class: 'board-wrap' }, boardEl);
  const status = el('div', { class: 'status' });
  const moves = el('div', { class: 'moves' });
  const retryButton = button('Retry', () => dispatch({ type: 'retry' }));
  const nextButton = button('Next move', () => dispatch({ type: 'step' }));
  nextButton.title = 'Right arrow';
  const buttons = el(
    'div',
    { class: 'buttons' },
    nextButton,
    button('New game', newGame),
    button('Flip board', () => {
      closePicker();
      orientation = opponent(orientation);
      render();
    }),
  );
  const info = el('section', { class: 'engine-info' });

  const gameText = el('textarea', { name: 'game', rows: '6', spellcheck: 'false', placeholder: 'Paste a PGN or a FEN' });
  const loadError = el('div', { class: 'error' });
  const loadBox = el(
    'details',
    { class: 'load' },
    el('summary', {}, 'Load PGN / FEN'),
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
  const nodesInput = el('input', {
    id: 'nodes',
    name: 'nodes',
    type: 'number',
    min: String(NODES_MIN),
    max: String(NODES_MAX),
    step: '1',
    value: String(settings.nodes),
  });
  const timeLimitInput = el('input', {
    id: 'timeLimitSeconds',
    name: 'timeLimitSeconds',
    type: 'number',
    min: String(TIME_LIMIT_MIN),
    max: String(TIME_LIMIT_MAX),
    step: '1',
    value: String(settings.timeLimitSeconds),
  });
  const batchSizeInput = el('input', {
    id: 'batchSize',
    name: 'batchSize',
    type: 'number',
    min: String(BATCH_SIZE_MIN),
    max: String(BATCH_SIZE_MAX),
    step: '1',
    value: String(settings.batchSize),
  });
  const radios = <T extends string>(name: string, options: readonly [T, string][], checked: T) =>
    options.map(([value, label]) => el('label', {}, el('input', { type: 'radio', name, value, checked: checked === value }), label));
  const deviceRadios = radios('device', DEVICES, settings.device);
  if (!HAS_WEBGPU) deviceRadios[1]!.querySelector('input')!.disabled = true;
  const searchRadios = radios('search', SEARCH_MODES, settings.search);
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
    el('fieldset', {}, el('legend', {}, 'Play as'), el('div', { class: 'choices' }, ...radios('side', SIDES, settings.side))),
  );
  settingsForm.addEventListener('submit', (event) => event.preventDefault());
  settingsForm.addEventListener('change', () => {
    const prev = settings;
    settings = readSettings();
    nodesInput.value = String(settings.nodes);
    timeLimitInput.value = String(settings.timeLimitSeconds);
    batchSizeInput.value = String(settings.batchSize);
    saveSettings(settings);
    if (settings.engineId !== prev.engineId || settings.device !== prev.device) loadEngine();
    if (settings.side !== prev.side) changeSide();
    if (settings.search !== prev.search) {
      log(`Move choice: ${SEARCH_MODES.find(([mode]) => mode === settings.search)?.[1]}, from the next engine move`);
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
      { class: 'game' },
      boardWrap,
      el('aside', { class: 'panel' }, el('div', { class: 'row' }, status, retryButton), buttons, loadBox, info, moves),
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

  const board = createBoard(boardEl, onBoardMove);
  const host: EngineHost = createWorkerHost(onHostMessage);
  log(`Game started: ${sidesText(state.human)}, seed ${gameSeed}`);
  renderEngines();
  render();
  void refreshModels();

  function dispatch(event: GameEvent): void {
    const prev = state;
    state = reduce(state, event);
    if (state !== prev) runEffects(prev, state);
    render();
  }

  function runEffects(prev: GameState, next: GameState): void {
    const prevId = pendingRequest(prev.turn);
    const nextId = pendingRequest(next.turn);
    if (prevId !== null && prevId !== nextId) host.stop(prevId);
    if (nextId !== null && nextId !== prevId) host.search(nextId, next.position.snapshot(), searchParams(next), settings.search);
    if (prev.engine.kind === 'error' && next.engine.kind === 'loading') {
      if (engine) host.init(engine);
      else void refreshModels();
    }
  }

  function searchParams(next: GameState): SearchParams {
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
      dispatch({ type: 'engineError', message: 'No models in models.json; see the Models section of the README' });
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
    log(`Engine: ${engineName(engine)} on the ${engine.device.toUpperCase()}`);
    host.init(engine);
  }

  function changeSide(): void {
    closePicker();
    const human = pickSide(settings);
    orientation = orientationFor(human, orientation);
    log(`Now ${sidesText(human)}`);
    dispatch({ type: 'setHuman', human });
  }

  // sanitizeSettings clamps a typed node count into range and keeps the previous one for an empty or invalid entry
  function readSettings(): GameSettings {
    const data = new FormData(settingsForm);
    const nodes = data.get('nodes');
    const timeLimitSeconds = data.get('timeLimitSeconds');
    const batchSize = data.get('batchSize');
    return sanitizeSettings({
      engineId: String(data.get('engine') ?? settings.engineId),
      side: data.get('side') ?? settings.side,
      nodes: nodes === null || nodes === '' ? settings.nodes : Number(nodes),
      timeLimitSeconds: timeLimitSeconds === null || timeLimitSeconds === '' ? settings.timeLimitSeconds : Number(timeLimitSeconds),
      batchSize: batchSize === null || batchSize === '' ? settings.batchSize : Number(batchSize),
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
      models = await loadManifest();
      modelStatus.replaceChildren(models.length === 0 ? 'No models listed in models.json yet.' : '');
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

  function onBoardMove(from: Key, to: Key): void {
    const candidates = state.position.legalMoves().filter((move) => move.from === from && move.to === to);
    const [first] = candidates;
    if (!first) {
      render();
      return;
    }
    if (candidates.length === 1) {
      dispatch({ type: 'humanMove', move: first.id });
      return;
    }
    cancelPromotion = openPromotionPicker(boardWrap, first.to, state.position.sideToMove, orientation, (piece) => {
      cancelPromotion = null;
      const chosen = candidates.find((move) => move.promotion === piece);
      if (chosen) dispatch({ type: 'humanMove', move: chosen.id });
      else render();
    });
  }

  function closePicker(): void {
    cancelPromotion?.();
  }

  function takeBack(): void {
    closePicker();
    dispatch({ type: 'undo' });
  }

  function newGame(): void {
    closePicker();
    gameSeed = randomSeed();
    const human = pickSide(settings);
    orientation = orientationFor(human, 'w');
    log(`New game: ${sidesText(human)}, seed ${gameSeed}`);
    dispatch(start ? { type: 'newGame', human, start } : { type: 'newGame', human });
  }

  function loadGame(): void {
    let loaded;
    try {
      loaded = parseGame(gameText.value);
    } catch (error) {
      loadError.textContent = errorMessage(error);
      return;
    }
    closePicker();
    loadError.textContent = '';
    gameSeed = randomSeed();
    if (settings.side !== 'analysis') {
      settings = { ...settings, side: 'analysis' };
      saveSettings(settings);
      settingsForm.querySelector<HTMLInputElement>('input[name="side"][value="analysis"]')!.checked = true;
      changeSide();
    }
    log(`Loaded ${loaded.sans.length} plies from ${loaded.position.startFen}, now at ${loaded.position.fen()}`);
    dispatch({ type: 'loadGame', position: loaded.position, sans: loaded.sans });
  }

  function render(): void {
    drawBoard(board, state.position, state.human === 'both' ? 'both' : (state.human ?? 'w'), state.turn.kind === 'human' || state.turn.kind === 'analysis', orientation);
    drawArrows(board, arrowMoves(state));
    status.textContent = statusText(state, loadPercent);
    retryButton.hidden = state.engine.kind !== 'error';
    nextButton.hidden = state.human !== null;
    nextButton.disabled = state.turn.kind !== 'paused';
    const heading = engine ? `${engineName(engine)}${device === null ? '' : ` · ${device.toUpperCase()}`}` : 'Engine';
    info.replaceChildren(el('h3', {}, heading), ...engineInfo(state));

    // Batch size only matters to MCTS
    batchSizeInput.disabled = settings.search !== 'mcts';

    // A game started from a FEN may begin with Black to move and a later move number
    const [, side, , , , fullmove] = state.position.startFen.split(' ');
    const offset = side === 'b' ? 1 : 0;
    const firstNumber = Number(fullmove) || 1;
    // Moves taken back but not replayed stay listed after the current one; clicking a move goes to the position after it
    const all = [...state.sans, ...[...state.redo].reverse().flat().map((ply) => ply.san)];
    const cells: HTMLElement[] = [];
    if (offset && all.length > 0) cells.push(el('span', { class: 'num' }, `${firstNumber}.`), el('span', {}, '…'));
    all.forEach((san, ply) => {
      const index = ply + offset;
      if (index % 2 === 0) cells.push(el('span', { class: 'num' }, `${firstNumber + index / 2}.`));
      const cell = el('button', { type: 'button', class: ply === state.sans.length - 1 ? 'move current' : ply >= state.sans.length ? 'move future' : 'move' }, san);
      cell.addEventListener('click', () => {
        closePicker();
        dispatch({ type: 'goto', ply: ply + 1 });
      });
      cells.push(cell);
    });
    moves.replaceChildren(...cells);
    const current = moves.querySelector<HTMLElement>('.current');
    moves.scrollTop = current ? current.offsetTop - moves.clientHeight / 2 : 0;
  }
}

function engineKey(engine: EngineChoice): string {
  return `${engine.model.id}:${engine.device}`;
}

function formatMegabytes(bytes: number): string {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

function engineInfo(state: GameState): HTMLElement[] {
  if (state.human === 'both') {
    const analysis = currentAnalysis(state);
    if (!analysis) return [el('p', { class: 'muted' }, state.turn.kind === 'over' ? 'The game is over in this position.' : 'Analysing…')];
    return searchInfo(analysis, 'Best');
  }
  if (!state.lastSearch) return [el('p', { class: 'muted' }, 'No engine move yet.')];
  return searchInfo(state.lastSearch, 'Played');
}

function searchInfo({ root, report }: LastSearch, label: string): HTMLElement[] {
  const nps = nodesPerSecond(report);
  const rows = topMoves(root, report, TOP_MOVES_SHOWN).map((move) =>
    el(
      'tr',
      {},
      el('td', {}, move.san),
      el('td', {}, move.share === null ? '–' : percent(move.share)),
      el('td', {}, signed(move.q)),
      el('td', {}, percent(move.prior)),
    ),
  );
  return [
    el('div', {}, `${label} `, el('strong', {}, sanOf(root, report.move))),
    report.rootWdl ? wdlBar(wdlForWhite(report.rootWdl, root.sideToMove)) : el('div', { class: 'muted' }, 'No W/D/L'),
    el(
      'div',
      { class: 'muted' },
      `${report.nodes.toLocaleString()} nodes · ${duration(report.timeMs)} · ${nps === null ? '–' : `${Math.round(nps).toLocaleString()} nodes/s`}`,
    ),
    el(
      'table',
      { class: 'top-moves' },
      el('thead', {}, el('tr', {}, el('th', {}, 'Move'), el('th', {}, 'Visits'), el('th', {}, 'Q'), el('th', {}, 'P'))),
      el('tbody', {}, ...rows),
    ),
  ];
}

function wdlBar({ white, draw, black }: WhiteWdl): HTMLElement {
  const bar = el('div', { class: 'wdl-bar' });
  for (const [kind, value] of [['white', white], ['draw', draw], ['black', black]] as const) {
    const segment = el('span', { class: kind });
    segment.style.width = `${value * 100}%`;
    bar.append(segment);
  }
  return el('div', {}, bar, el('div', { class: 'muted' }, `White ${percent(white)} · Draw ${percent(draw)} · Black ${percent(black)}`));
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function signed(value: number): string {
  return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`;
}

function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function statusText(state: GameState, loadPercent: number | null): string {
  if (state.turn.kind === 'over') return describeResult(state.turn.result, state.human);
  if (state.engine.kind === 'error') return `Engine error: ${state.engine.message}`;
  const loading = loadPercent === null ? 'engine loading…' : `downloading model ${loadPercent}%`;
  if (state.turn.kind === 'human') return state.engine.kind === 'loading' ? `Your move (${loading})` : 'Your move';
  if (state.turn.kind === 'analysis') {
    const toMove = `Analysis, ${colorName(state.position.sideToMove)} to move`;
    if (state.engine.kind === 'loading') return `${toMove} (${loading})`;
    return currentAnalysis(state) ? toMove : `${toMove}, analysing…`;
  }
  if (state.turn.kind === 'paused') {
    const toMove = `${colorName(state.position.sideToMove)} to move, press Next move`;
    return state.engine.kind === 'loading' ? `${toMove} (${loading})` : toMove;
  }
  return state.engine.kind === 'loading' ? `${loading[0]!.toUpperCase()}${loading.slice(1)}` : 'Engine thinking…';
}

function describeResult(result: GameResult, human: Sides): string {
  const score = resultScore(result);
  switch (result.kind) {
    case 'checkmate':
      if (human === null || human === 'both') return `Checkmate, ${colorName(result.winner)} wins (${score})`;
      return `Checkmate, ${result.winner === human ? 'you win' : 'engine wins'} (${score})`;
    case 'draw':
      return `Draw: ${result.reasons.join(', ')} (${score})`;
  }
}

function pickSide(settings: GameSettings): Sides {
  if (settings.side === 'engine') return null;
  if (settings.side === 'analysis') return 'both';
  if (settings.side !== 'random') return settings.side;
  return Math.random() < 0.5 ? 'w' : 'b';
}

function sidesText(human: Sides): string {
  if (human === 'both') return 'analysis, you move both sides';
  return human === null ? 'engine plays both sides' : `you play ${colorName(human)}`;
}

// Analysis keeps the board the way it was turned
function orientationFor(human: Sides, current: Color): Color {
  if (human === 'both') return current;
  return human ?? 'w';
}

function randomSeed(): number {
  return crypto.getRandomValues(new Uint32Array(1))[0]!;
}

function colorName(color: Color): string {
  return color === 'w' ? 'White' : 'Black';
}

function button(label: string, onClick: () => void): HTMLButtonElement {
  const node = el('button', { type: 'button' }, label);
  node.addEventListener('click', onClick);
  return node;
}
