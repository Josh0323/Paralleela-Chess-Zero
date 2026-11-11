import { PMCTS_V4_TABLE1_PUCT, hash32, opponent, type ChessState, type Color } from '../src/index.js';
import type { SearchParams } from '../src/engine/contract.js';
import { createBoard, drawArrows, drawBoard, type Key } from './board';
import { createGame, reduce, resultScore, type GameEvent, type GameResult, type GameState } from './controller';
import { el } from './dom';
import { errorMessage, type EngineHost, type HostMessage } from './engine/host';
import { createWorkerHost } from './engine/worker-host';
import { log } from './log';
import { engineName, type Device, type EngineChoice } from './models';
import { toPgn } from './pgn';
import { openPromotionPicker } from './promotion';
import { arrowMoves, nodesPerSecond, sanOf, topMoves, wdlForWhite, type WhiteWdl } from './report';
import type { GameSettings } from './settings';

export interface GameOptions {
  readonly settings: GameSettings;
  readonly engine: EngineChoice;
  readonly start?: ChessState;
  readonly onExit: () => void;
}

export function renderGame(root: HTMLElement, { settings, engine, start, onExit }: GameOptions): void {
  let state = createGame(pickSide(settings), start);
  let orientation: Color = state.human ?? 'w';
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
  const resignButton = button('Resign', () => {
    closePicker();
    dispatch({ type: 'resign' });
  });
  const buttons = el(
    'div',
    { class: 'buttons' },
    nextButton,
    button('New game', newGame),
    resignButton,
    button('Flip board', () => {
      closePicker();
      orientation = opponent(orientation);
      render();
    }),
    button('Back to setup', exit),
  );
  const info = el('section', { class: 'engine-info' });
  const copyButtons = el(
    'div',
    { class: 'buttons' },
    button('Copy FEN', () => void copy('FEN', state.position.fen())),
    button('Copy PGN', () => void copy('PGN', toPgn(state, players()))),
  );
  root.replaceChildren(
    el(
      'div',
      { class: 'game' },
      boardWrap,
      el('aside', { class: 'panel' }, el('div', { class: 'row' }, status, retryButton), buttons, info, copyButtons, moves),
    ),
  );

  const board = createBoard(boardEl, onBoardMove);
  const host: EngineHost = createWorkerHost(onHostMessage);
  log(`Game started: ${sidesText(state.human)}, seed ${gameSeed}`);
  host.init(engine);
  render();

  function dispatch(event: GameEvent): void {
    const prev = state;
    state = reduce(state, event);
    if (state !== prev) runEffects(prev, state);
    render();
  }

  function runEffects(prev: GameState, next: GameState): void {
    const prevId = prev.turn.kind === 'engine' ? prev.turn.requestId : null;
    const nextId = next.turn.kind === 'engine' ? next.turn.requestId : null;
    if (prevId !== null && prevId !== nextId) host.stop(prevId);
    if (nextId !== null && nextId !== prevId) host.search(nextId, next.position.snapshot(), searchParams(next));
    if (prev.engine.kind === 'error' && next.engine.kind === 'loading') host.init(engine);
  }

  function searchParams(next: GameState): SearchParams {
    return {
      algorithm: 'puct',
      backend: 'cpu',
      nodes: settings.nodes,
      // TODO(Ethan): confirm these PUCT defaults (exploration schedule, unvisited Q, move temperature)
      exploration: PMCTS_V4_TABLE1_PUCT,
      unvisitedValue: 0,
      moveTemperature: 0,
      seed: hash32(gameSeed + next.position.ply),
    };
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
        device = message.device ?? null;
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
        log(`Engine plays ${move} (${nodes} nodes, ${timeMs.toFixed(0)} ms)`);
        dispatch({ type: 'engineMove', requestId: message.requestId, report: message.report });
        break;
      }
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

  function newGame(): void {
    closePicker();
    gameSeed = randomSeed();
    const human = pickSide(settings);
    orientation = human ?? 'w';
    log(`New game: ${sidesText(human)}, seed ${gameSeed}`);
    dispatch(start ? { type: 'newGame', human, start } : { type: 'newGame', human });
  }

  function exit(): void {
    closePicker();
    host.dispose();
    board.destroy();
    onExit();
  }

  function players(): { white: string; black: string } {
    const name = engineName(engine);
    if (state.human === null) return { white: name, black: name };
    return state.human === 'w' ? { white: 'You', black: name } : { white: name, black: 'You' };
  }

  async function copy(label: string, text: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      log(`Copied ${label}`);
    } catch (error) {
      log(`Could not copy ${label} (${errorMessage(error)}). Here it is:\n${text}`, 'error');
    }
  }

  function render(): void {
    drawBoard(board, state.position, state.human ?? 'w', state.turn.kind === 'human', orientation);
    drawArrows(board, arrowMoves(state));
    status.textContent = statusText(state, loadPercent);
    retryButton.hidden = state.engine.kind !== 'error';
    nextButton.hidden = state.human !== null;
    nextButton.disabled = state.turn.kind !== 'paused';
    resignButton.hidden = state.human === null;
    resignButton.disabled = state.turn.kind === 'over';
    info.replaceChildren(el('h3', {}, engineName(engine), device === null ? '' : ` · ${device.toUpperCase()}`), ...engineInfo(state));

    // A game started from a FEN may begin with Black to move and a later move number
    const [, side, , , , fullmove] = state.position.startFen.split(' ');
    const offset = side === 'b' ? 1 : 0;
    const firstNumber = Number(fullmove) || 1;
    const cells: HTMLElement[] = [];
    if (offset && state.sans.length > 0) cells.push(el('span', { class: 'num' }, `${firstNumber}.`), el('span', {}, '…'));
    state.sans.forEach((san, ply) => {
      const index = ply + offset;
      if (index % 2 === 0) cells.push(el('span', { class: 'num' }, `${firstNumber + index / 2}.`));
      cells.push(el('span', {}, san));
    });
    moves.replaceChildren(...cells);
    moves.scrollTop = moves.scrollHeight;
  }
}

function engineInfo(state: GameState): HTMLElement[] {
  const search = state.lastSearch;
  if (!search) return [el('p', { class: 'muted' }, 'No engine move yet.')];
  const { root, report } = search;
  const nps = nodesPerSecond(report);
  const rows = topMoves(root, report).map((move) =>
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
    el('div', {}, 'Played ', el('strong', {}, sanOf(root, report.move))),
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
  if (state.turn.kind === 'paused') {
    const toMove = `${colorName(state.position.sideToMove)} to move, press Next move`;
    return state.engine.kind === 'loading' ? `${toMove} (${loading})` : toMove;
  }
  return state.engine.kind === 'loading' ? `${loading[0]!.toUpperCase()}${loading.slice(1)}` : 'Engine thinking…';
}

function describeResult(result: GameResult, human: Color | null): string {
  const score = resultScore(result);
  switch (result.kind) {
    case 'checkmate':
      if (human === null) return `Checkmate, ${colorName(result.winner)} wins (${score})`;
      return `Checkmate, ${result.winner === human ? 'you win' : 'engine wins'} (${score})`;
    case 'resign':
      return `You resigned (${score})`;
    case 'draw':
      return `Draw: ${result.reasons.join(', ')} (${score})`;
  }
}

function pickSide(settings: GameSettings): Color | null {
  if (settings.side === 'engine') return null;
  if (settings.side !== 'random') return settings.side;
  return Math.random() < 0.5 ? 'w' : 'b';
}

function sidesText(human: Color | null): string {
  return human === null ? 'engine plays both sides' : `you play ${colorName(human)}`;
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
