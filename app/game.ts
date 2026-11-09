import { PMCTS_V4_TABLE1_PUCT, hash32, opponent, type Color } from '../src/index.js';
import type { SearchParams } from '../src/engine/contract.js';
import { createBoard, drawBoard, type Key } from './board';
import { createGame, reduce, resultScore, type GameEvent, type GameResult, type GameState } from './controller';
import { el } from './dom';
import type { EngineHost, HostMessage } from './engine/host';
import { createLocalHost } from './engine/local-host';
import { log } from './log';
import type { EngineChoice } from './models';
import type { GameSettings } from './settings';

export interface GameOptions {
  readonly settings: GameSettings;
  readonly engine: EngineChoice;
  readonly onExit: () => void;
}

export function renderGame(root: HTMLElement, { settings, engine, onExit }: GameOptions): void {
  let state = createGame(pickSide(settings));
  let orientation: Color = state.human;
  let gameSeed = randomSeed();

  const boardEl = el('div', { class: 'board' });
  const status = el('div', { class: 'status' });
  const moves = el('div', { class: 'moves' });
  const retryButton = button('Retry', () => dispatch({ type: 'retry' }));
  const resignButton = button('Resign', () => dispatch({ type: 'resign' }));
  const buttons = el(
    'div',
    { class: 'buttons' },
    button('New game', newGame),
    resignButton,
    button('Flip board', () => {
      orientation = opponent(orientation);
      render();
    }),
    button('Back to setup', exit),
  );
  root.replaceChildren(
    el('div', { class: 'game' }, boardEl, el('aside', { class: 'panel' }, el('div', { class: 'row' }, status, retryButton), buttons, moves)),
  );

  const board = createBoard(boardEl, onBoardMove);
  const host: EngineHost = createLocalHost(onHostMessage);
  log(`Game started: you play ${colorName(state.human)}, seed ${gameSeed}`);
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
      exploration: PMCTS_V4_TABLE1_PUCT,
      unvisitedValue: 0,
      moveTemperature: 0,
      seed: hash32(gameSeed + next.position.ply),
    };
  }

  function onHostMessage(message: HostMessage): void {
    switch (message.type) {
      case 'loading':
        dispatch({ type: 'engineLoading' });
        break;
      case 'ready':
        log('Engine ready');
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
    const move = candidates.find((candidate) => candidate.promotion === 'q') ?? candidates[0];
    if (move) dispatch({ type: 'humanMove', move: move.id });
    else render();
  }

  function newGame(): void {
    gameSeed = randomSeed();
    const human = pickSide(settings);
    orientation = human;
    log(`New game: you play ${colorName(human)}, seed ${gameSeed}`);
    dispatch({ type: 'newGame', human });
  }

  function exit(): void {
    host.dispose();
    board.destroy();
    onExit();
  }

  function render(): void {
    drawBoard(board, state.position, state.human, state.turn.kind === 'human', orientation);
    status.textContent = statusText(state);
    retryButton.hidden = state.engine.kind !== 'error';
    resignButton.disabled = state.turn.kind === 'over';

    const cells: HTMLElement[] = [];
    state.sans.forEach((san, ply) => {
      if (ply % 2 === 0) cells.push(el('span', { class: 'num' }, `${ply / 2 + 1}.`));
      cells.push(el('span', {}, san));
    });
    moves.replaceChildren(...cells);
    moves.scrollTop = moves.scrollHeight;
  }
}

function statusText(state: GameState): string {
  if (state.turn.kind === 'over') return describeResult(state.turn.result, state.human);
  if (state.engine.kind === 'error') return `Engine error: ${state.engine.message}`;
  if (state.turn.kind === 'human') return state.engine.kind === 'loading' ? 'Your move (engine loading…)' : 'Your move';
  return state.engine.kind === 'loading' ? 'Loading engine…' : 'Engine thinking…';
}

function describeResult(result: GameResult, human: Color): string {
  const score = resultScore(result);
  switch (result.kind) {
    case 'checkmate':
      return `Checkmate, ${result.winner === human ? 'you win' : 'engine wins'} (${score})`;
    case 'resign':
      return `You resigned (${score})`;
    case 'draw':
      return `Draw: ${result.reasons.join(', ')} (${score})`;
  }
}

function pickSide(settings: GameSettings): Color {
  if (settings.side !== 'random') return settings.side;
  return Math.random() < 0.5 ? 'w' : 'b';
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
