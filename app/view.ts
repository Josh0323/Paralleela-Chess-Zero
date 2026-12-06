import type { Side } from '../src/index.js';
import { other, type GameState, type LastSearch, type PlayerKind, type Position } from './controller';
import { el } from './dom';
import { errorMessage } from './engine/host';
import type { GameBoard, GameUi, PositionGameLoader, SingleLoader } from './game';
import {
  COMPUTE_DEVICE,
  COMPUTE_LABELS,
  GAME_COMPUTES,
  GPU_TREE_COMPUTE,
  TREES,
  computeIdFor,
  searchOf,
  treeOf,
  type AppModel,
  type ComputeId,
  type Game,
} from './models';
import { percent, searchInfo, sideWdl, topMovesTable, type SideWdl } from './report';
import { BATCH_SIZE_MAX, BATCH_SIZE_MIN, TIME_LIMIT_MAX, TIME_LIMIT_MIN, sanitizePlayer, type GameSettings, type PlayerSettings } from './settings';

export const HAS_WEBGPU = 'gpu' in navigator;

const SIDES: readonly Side[] = ['w', 'b'];
const KINDS: Readonly<Record<PlayerKind, string>> = { human: 'Human', engine: 'Engine' };
const NEUTRAL_WDL: SideWdl = { w: 0.5, draw: 0, b: 0.5 };

export interface Actions<P extends Position> {
  humanMove(move: string): void;
  newGame(): void;
  flip(): void;
  goto(ply: number): void;
  loadGame(position: P, labels: readonly string[]): void;
  /** Read the new values with view.readSettings */
  settingsChanged(): void;
}

export interface Frame<P extends Position> {
  readonly state: GameState<P>;
  readonly orientation: Side;
  /** The search whose arrows (or column shares) the board shows */
  readonly boardSearch: LastSearch<P> | null;
  /** The search the eval bar shows */
  readonly evalSearch: LastSearch<P> | null;
  readonly panels: Readonly<Record<Side, PanelFrame<P>>>;
}

export interface PanelFrame<P extends Position> {
  readonly loadPercent: number | null;
  readonly error: string | null;
  readonly search: LastSearch<P> | null;
  /** Nodes this side searched over the game so far; null before its first search */
  readonly totalNodes: number | null;
}

export interface View<P extends Position> {
  readonly board: GameBoard<P>;
  render(frame: Frame<P>): void;
  syncInputs(settings: GameSettings, models: readonly AppModel[]): void;
  /** The settings the inputs now show; invalid or empty entries keep prev's value */
  readSettings(prev: GameSettings): GameSettings;
  setModelStatus(text: string, isError?: boolean): void;
}

interface Panel {
  readonly card: HTMLElement;
  readonly kindInputs: readonly HTMLInputElement[];
  readonly engineList: HTMLSelectElement;
  readonly treeInputs: readonly HTMLInputElement[];
  readonly computeSelect: HTMLSelectElement;
  readonly timeLimitInput: HTMLInputElement;
  readonly batchSizeInput: HTMLInputElement;
  readonly autoPlayInput: HTMLInputElement;
  readonly loadingEl: HTMLElement;
  readonly errorRow: HTMLElement;
  readonly errorEl: HTMLElement;
  readonly topMovesEl: HTMLElement;
  readonly statsCard: HTMLElement;
  readonly nodesValueEl: HTMLElement;
  readonly npsValueEl: HTMLElement;
  readonly totalNodesValueEl: HTMLElement;
}

// Builds the page once; after that, render() and syncInputs() only update what is already there
export function createView<P extends Position>(root: HTMLElement, ui: GameUi<P>, actions: Actions<P>): View<P> {
  const boardWrap = el('div', { class: 'board-wrap' });
  const evalSegments = { w: el('span', { class: 'w' }), draw: el('span', { class: 'draw' }), b: el('span', { class: 'b' }) };
  const evalBar = el('div', { class: 'eval-bar' });
  const boardRow = el('div', { class: 'board-row' }, evalBar, boardWrap);

  const moves = el('div', { class: 'moves' });
  moves.addEventListener('click', (event) => {
    const ply = (event.target as HTMLElement).closest<HTMLElement>('button.move')?.dataset['ply'];
    if (ply !== undefined) actions.goto(Number(ply));
  });
  const nav = {
    first: navButton('First move', 'M5 4v16M19 4 8 12l11 8z'),
    prev: navButton('Previous move', 'M15 4 7 12l8 8z'),
    next: navButton('Next move', 'M9 4l8 8-8 8z'),
    last: navButton('Last move', 'M19 4v16M5 4l11 8-11 8z'),
  };
  const movesNav = el('div', { class: 'moves-nav' }, nav.first, nav.prev, nav.next, nav.last);
  movesNav.addEventListener('click', (event) => {
    const ply = (event.target as HTMLElement).closest<HTMLButtonElement>('button:not(:disabled)')?.dataset['ply'];
    if (ply !== undefined) actions.goto(Number(ply));
  });
  const loadBox = ui.loader.kind === 'single' ? singleLoadBox(ui.loader, actions) : positionGameLoadBox(ui.loader, actions);
  // In the board's grid column so it matches the board's width
  boardRow.append(loadBox.element);

  const flipButton = button('Flip board', actions.flip);
  flipButton.disabled = !ui.flippable;
  const newGameButton = button('New game', () => {
    loadBox.reset();
    actions.newGame();
  });
  const buttons = el('div', { class: 'buttons' }, newGameButton, flipButton);
  const movesPanel = el('div', { class: 'player moves-panel' }, buttons, movesNav, moves);
  const modelStatus = el('div', { class: 'muted' });
  const panels: Readonly<Record<Side, Panel>> = { w: createPanel(ui, 'w'), b: createPanel(ui, 'b') };
  // Cards ordered on render so each sits nearer its side's player card
  const statsCol = el('div', { class: 'stats-col' });
  const middleRow = el('div', { class: 'middle-row' }, movesPanel, statsCol);

  // Ordered on render so the side drawn on top of the board gets the top card
  const players = el('div', { class: 'players' });
  const settingsForm = el(
    'form',
    { class: 'settings' },
    el('div', { class: 'row' }, modelStatus),
    players,
  );
  settingsForm.addEventListener('submit', (event) => event.preventDefault());
  settingsForm.addEventListener('change', actions.settingsChanged);

  root.replaceChildren(el('div', { class: `game ${ui.game}` }, el('div', { class: 'board-column' }, boardRow), settingsForm));
  const board = ui.mountBoard(boardWrap, actions.humanMove);

  // Rebuilt only when the moves change, not on every progress tick
  let shownMoves = '';
  let shownTop: Side | null = null;

  function render(frame: Frame<P>): void {
    const { state, orientation } = frame;
    board.draw(state, state.turn.kind !== 'over', orientation, frame.boardSearch);
    const top = other(orientation);
    if (shownTop !== top) {
      shownTop = top;
      players.replaceChildren(panels[top].card, middleRow, panels[orientation].card);
      statsCol.replaceChildren(panels[top].statsCard, panels[orientation].statsCard);
    }
    renderEvalBar(frame.evalSearch, top);
    for (const side of SIDES) renderPanel(panels[side], ui, frame.panels[side]);

    // A chess game started from a FEN may begin with Black to move and a later move number
    const start = ui.rules.rewind(state.position, 0);
    // Taken-back moves stay listed after the current one
    const all = [...state.labels, ...[...state.redo].reverse().flat().map((ply) => ply.label)];
    loadBox.sync?.(state.position, all, start);
    const result = state.turn.kind === 'over' ? ui.describe(state.turn.result) : '';
    const key = `${ui.firstMoveNumber(start)} ${start.sideToMove} ${state.labels.length} ${all.join(' ')} ${result}`;
    if (key !== shownMoves) {
      shownMoves = key;
      renderMoves(all, state.labels.length, start, result);
      renderNav(state.labels.length, all.length);
    }
  }

  function renderNav(played: number, total: number): void {
    const targets = { first: 0, prev: played - 1, next: played + 1, last: total };
    for (const [name, ply] of Object.entries(targets) as [keyof typeof nav, number][]) {
      nav[name].dataset['ply'] = String(ply);
      nav[name].disabled = ply < 0 || ply > total || ply === played;
    }
  }

  function renderEvalBar(search: LastSearch<P> | null, top: Side): void {
    const wdl = search?.report.rootWdl ? sideWdl(search.report.rootWdl, search.root.sideToMove) : NEUTRAL_WDL;
    if (evalBar.firstElementChild !== evalSegments[top]) evalBar.replaceChildren(evalSegments[top], evalSegments.draw, evalSegments[other(top)]);
    for (const kind of ['w', 'draw', 'b'] as const) evalSegments[kind].style.height = `${wdl[kind] * 100}%`;
    evalBar.title = search ? `${ui.sides.w} ${percent(wdl.w)} · Draw ${percent(wdl.draw)} · ${ui.sides.b} ${percent(wdl.b)}` : 'No evaluation yet';
  }

  // Grouped into pairs ("24. Qc3 Nb7") so the list wraps freely
  function renderMoves(all: readonly string[], played: number, start: P, result: string): void {
    const offset = start.sideToMove === 'b' ? 1 : 0;
    const firstNumber = ui.firstMoveNumber(start);
    const pairs: HTMLElement[] = [];
    let pair: HTMLElement[] = [];
    const flushPair = () => {
      if (pair.length > 0) pairs.push(el('span', { class: 'pair' }, ...pair));
      pair = [];
    };
    if (offset && all.length > 0) pair.push(el('span', { class: 'num' }, `${firstNumber}.`), el('span', { class: 'ellipsis' }, '…'));
    all.forEach((label, ply) => {
      const index = ply + offset;
      if (index % 2 === 0) {
        flushPair();
        pair.push(el('span', { class: 'num' }, `${firstNumber + index / 2}.`));
      }
      const kind = ply === played - 1 ? 'move current' : ply >= played ? 'move future' : 'move';
      pair.push(el('button', { type: 'button', class: kind, 'data-ply': String(ply + 1) }, label));
    });
    flushPair();
    moves.replaceChildren(...pairs, ...(result ? [el('div', { class: 'result' }, result)] : []));
    const current = moves.querySelector<HTMLElement>('.current');
    // A finished game shows its last move and the result under it
    moves.scrollTop = result ? moves.scrollHeight : current ? current.offsetTop - moves.clientHeight / 2 : 0;
  }

  return {
    board,
    render,
    syncInputs(settings, models) {
      for (const side of SIDES) syncPanelInputs(panels[side], ui.game, settings[side], models);
    },
    readSettings(prev) {
      return { w: readPanel(panels.w, ui.game, prev.w), b: readPanel(panels.b, ui.game, prev.b) };
    },
    setModelStatus(text, isError = false) {
      modelStatus.replaceChildren(isError ? el('span', { class: 'error' }, text) : text);
    },
  };
}

interface LoadBox<P extends Position> {
  readonly element: HTMLElement;
  readonly sync?: (position: P, all: readonly string[], start: P) => void;
  /** Clears load errors, so a synced box shows the game again */
  readonly reset: () => void;
}

function loadText<P extends Position>(loader: SingleLoader<P> | PositionGameLoader<P>, actions: Actions<P>, text: string, errorEl: HTMLElement): void {
  let loaded;
  try {
    loaded = loader.parse(text);
  } catch (error) {
    errorEl.textContent = errorMessage(error);
    return;
  }
  errorEl.textContent = '';
  // Board clicks don't blur the box, which would otherwise stay frozen out of the live sync
  (document.activeElement as HTMLElement | null)?.blur();
  actions.loadGame(loaded.position, loaded.labels);
}

function singleLoadBox<P extends Position>(loader: SingleLoader<P>, actions: Actions<P>): LoadBox<P> {
  const gameText = el('textarea', { name: 'game', rows: '6', spellcheck: 'false', placeholder: loader.placeholder });
  const loadError = el('div', { class: 'error' });
  const element = el(
    'details',
    { class: 'load' },
    el('summary', {}, loader.summary),
    gameText,
    el('div', { class: 'row' }, button('Load', () => loadText(loader, actions, gameText.value, loadError)), loadError),
    el('p', { class: 'muted' }, 'Opens for two human players at the final position. Click a move or use ← and → to go to a position.'),
  );
  return { element, reset: () => (loadError.textContent = '') };
}

function positionGameLoadBox<P extends Position>(loader: PositionGameLoader<P>, actions: Actions<P>): LoadBox<P> {
  const fenInput = el('input', { type: 'text', class: 'fen-pgn-box', name: 'fen', spellcheck: 'false', autocomplete: 'off', placeholder: loader.positionPlaceholder });
  const fenError = el('span', { class: 'fen-pgn-error' });
  const pgnText = el('textarea', { class: 'fen-pgn-box', name: 'pgn', rows: '3', spellcheck: 'false', placeholder: loader.gamePlaceholder });
  const pgnError = el('span', { class: 'fen-pgn-error' });
  for (const [box, errorEl] of [[fenInput, fenError], [pgnText, pgnError]] as const) {
    box.addEventListener('change', () => loadText(loader, actions, box.value, errorEl));
    box.addEventListener('keydown', (event) => {
      const { key, shiftKey } = event as KeyboardEvent;
      if (key !== 'Enter' || (box === pgnText && shiftKey)) return;
      event.preventDefault();
      loadText(loader, actions, box.value, errorEl);
    });
    box.addEventListener('focus', () => (errorEl.textContent = ''));
  }
  const row = (label: string, box: HTMLElement, errorEl: HTMLElement) =>
    el('div', { class: 'fen-pgn-row' }, el('span', { class: 'fen-pgn-label' }, label), el('div', { class: 'fen-pgn-col' }, box, errorEl));
  return {
    element: el('div', { class: 'fen-pgn' }, row(loader.positionLabel, fenInput, fenError), row(loader.gameLabel, pgnText, pgnError)),
    sync(position, all, start) {
      // Don't clobber typing or an error that hasn't been seen yet
      if (document.activeElement !== fenInput && fenError.textContent === '') fenInput.value = loader.serializePosition(position);
      if (document.activeElement !== pgnText && pgnError.textContent === '') pgnText.value = loader.serializeGame(all, start);
    },
    reset() {
      fenError.textContent = '';
      pgnError.textContent = '';
    },
  };
}

function createPanel<P extends Position>(ui: GameUi<P>, side: Side): Panel {
  const numberInput = (name: string, min: number, max: number) =>
    el('input', { id: `${name}-${side}`, name: `${name}-${side}`, type: 'number', min: String(min), max: String(max), step: '1' });
  const kindRadios = radios(`kind-${side}`, KINDS);
  const engineList = el('select', { name: `engine-${side}` });
  const treeRadios = radios(`tree-${side}`, TREES);
  treeRadios[1]!.input.disabled = !HAS_WEBGPU;
  const computeSelect = el(
    'select',
    { name: `compute-${side}` },
    ...GAME_COMPUTES[ui.game].map((id) => el('option', { value: id, disabled: !HAS_WEBGPU && COMPUTE_DEVICE[id] !== 'cpu' }, COMPUTE_LABELS[id])),
  );
  const timeLimitInput = numberInput('timeLimitSeconds', TIME_LIMIT_MIN, TIME_LIMIT_MAX);
  const batchSizeInput = numberInput('batchSize', BATCH_SIZE_MIN, BATCH_SIZE_MAX);
  const autoPlayInput = el('input', { id: `autoPlay-${side}`, name: `autoPlay-${side}`, type: 'checkbox' });
  const loadingEl = el('span', { class: 'muted' }, '');
  const errorEl = el('span', { class: 'error' }, '');
  const errorRow = el('div', { class: 'row', hidden: true }, errorEl);
  const topMovesEl = el('div', {});
  const nodesValueEl = el('span', { class: 'stat-value' }, '–');
  const npsValueEl = el('span', { class: 'stat-value' }, '–');
  const totalNodesValueEl = el('span', { class: 'stat-value' }, '–');
  const statsCard = el(
    'div',
    { class: 'player stats-card', title: 'Search speed and node count of the last move, and the nodes searched over the whole game' },
    el('h3', {}, ui.sides[side]),
    el(
      'div',
      { class: 'stats-grid' },
      el('div', { class: 'stat' }, el('span', { class: 'stat-label' }, 'Nodes/s'), npsValueEl),
      el('div', { class: 'stat' }, el('span', { class: 'stat-label' }, 'Move'), nodesValueEl),
      el('div', { class: 'stat' }, el('span', { class: 'stat-label' }, 'Total'), totalNodesValueEl),
    ),
  );

  const field = (label: string, ...control: (Node | string)[]) => el('div', { class: 'field-row' }, el('span', { class: 'field-label' }, label), ...control);
  const card = el(
    'div',
    { class: 'player' },
    el(
      'div',
      { class: 'player-header' },
      el('h3', {}, ui.sides[side]),
      loadingEl,
      el(
        'label',
        { class: 'autoplay', title: 'Play this side’s move on the board as soon as the engine finds one; uncheck to review it first' },
        autoPlayInput,
        'Auto',
      ),
    ),
    el(
      'div',
      { class: 'player-body' },
      el(
        'div',
        { class: 'config-col' },
        field('Player', el('div', { class: 'choices-row' }, ...kindRadios.map((radio) => radio.label))),
        field('Engine', engineList),
        field('Tree', el('div', { class: 'choices-row' }, ...treeRadios.map((radio) => radio.label))),
        field('Backend', computeSelect),
        HAS_WEBGPU ? '' : el('p', { class: 'muted' }, 'WebGPU is not available in this browser'),
        field('Time limit', el('label', { class: 'field' }, timeLimitInput, ' seconds')),
        field('Batch size', batchSizeInput),
      ),
      el('div', { class: 'search-col' }, topMovesEl),
    ),
    errorRow,
  );

  return {
    card,
    kindInputs: kindRadios.map((radio) => radio.input),
    engineList,
    treeInputs: treeRadios.map((radio) => radio.input),
    computeSelect,
    timeLimitInput,
    batchSizeInput,
    autoPlayInput,
    loadingEl,
    errorRow,
    errorEl,
    topMovesEl,
    statsCard,
    nodesValueEl,
    npsValueEl,
    totalNodesValueEl,
  };
}

function syncPanelInputs(panel: Panel, game: Game, cfg: PlayerSettings, models: readonly AppModel[]): void {
  for (const input of panel.kindInputs) input.checked = input.value === cfg.kind;
  const selected = models.some((model) => model.id === cfg.engineId) ? cfg.engineId : models[0]?.id;
  panel.engineList.replaceChildren(...models.map((model) => el('option', { value: model.id, selected: model.id === selected }, model.name)));
  const tree = treeOf(cfg.search);
  for (const input of panel.treeInputs) input.checked = input.value === tree;
  // A GPU tree forces its game's one GPU-resident compute
  panel.computeSelect.value = tree === 'gpu' ? GPU_TREE_COMPUTE[game] : computeIdFor(cfg.device);
  panel.computeSelect.disabled = tree === 'gpu';
  panel.timeLimitInput.value = String(cfg.timeLimitSeconds);
  panel.batchSizeInput.value = String(cfg.batchSize);
  panel.batchSizeInput.disabled = cfg.search !== 'mcts';
  panel.autoPlayInput.checked = cfg.autoPlay;
}

function readPanel(panel: Panel, game: Game, prev: PlayerSettings): PlayerSettings {
  const tree = panel.treeInputs.find((input) => input.checked)?.value;
  const compute = tree === 'gpu' ? GPU_TREE_COMPUTE[game] : (panel.computeSelect.value as ComputeId);
  const number = (input: HTMLInputElement) => (input.value === '' ? undefined : Number(input.value));
  return sanitizePlayer(
    {
      kind: panel.kindInputs.find((input) => input.checked)?.value,
      engineId: panel.engineList.value || prev.engineId,
      device: COMPUTE_DEVICE[compute],
      search: tree === 'cpu' || tree === 'gpu' ? searchOf(tree) : undefined,
      timeLimitSeconds: number(panel.timeLimitInput),
      batchSize: number(panel.batchSizeInput),
      autoPlay: panel.autoPlayInput.checked,
    },
    prev,
  );
}

function renderPanel<P extends Position>(panel: Panel, ui: GameUi<P>, frame: PanelFrame<P>): void {
  panel.loadingEl.textContent = frame.loadPercent === null ? '' : `downloading model ${frame.loadPercent}%`;
  panel.errorRow.hidden = frame.error === null;
  panel.errorEl.textContent = frame.error ?? '';
  panel.totalNodesValueEl.textContent = frame.totalNodes === null ? '–' : frame.totalNodes.toLocaleString();
  if (!frame.search) {
    panel.topMovesEl.replaceChildren(topMovesTable([]));
    panel.nodesValueEl.textContent = '–';
    panel.npsValueEl.textContent = '–';
    return;
  }
  const info = searchInfo(ui.rules, frame.search);
  panel.topMovesEl.replaceChildren(info.table);
  panel.nodesValueEl.textContent = info.nodes.toLocaleString();
  panel.npsValueEl.textContent = info.nps === null ? '–' : Math.round(info.nps).toLocaleString();
}

function radios(name: string, options: Readonly<Record<string, string>>): { label: HTMLLabelElement; input: HTMLInputElement }[] {
  return Object.entries(options).map(([value, text]) => {
    const input = el('input', { type: 'radio', name, value });
    return { label: el('label', {}, input, text), input };
  });
}

function navButton(label: string, path: string): HTMLButtonElement {
  const node = el('button', { type: 'button', title: label, 'aria-label': label });
  node.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
  return node;
}

function button(label: string, onClick: () => void): HTMLButtonElement {
  const node = el('button', { type: 'button' }, label);
  node.addEventListener('click', onClick);
  return node;
}
