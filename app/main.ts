import './style.css';
import { ChessState } from '../src/index.js';
import { chessUi } from './chess';
import { connect4Ui } from './connect4';
import { el, log } from './dom';
import { errorMessage } from './engine/host';
import { renderGame } from './game';
import { GAMES } from './models';

// ?fen=<FEN> starts every chess game from that position, for debugging
function startFromUrl(params: URLSearchParams): ChessState | undefined {
  const fen = params.get('fen');
  if (!fen) return undefined;
  try {
    const state = ChessState.fromFen(fen);
    log(`Starting from FEN ${state.fen()}`);
    return state;
  } catch (error) {
    log(`Ignoring ?fen: ${errorMessage(error)}`, 'error');
    return undefined;
  }
}

// ?game= picks the game; each game is its own page load, so leaving one shuts its engine down
function renderPicker(root: HTMLElement): void {
  const links = Object.entries(GAMES).map(([id, name]) => el('a', { class: 'picker-game', href: `?game=${id}` }, name));
  root.replaceChildren(el('div', { class: 'picker' }, el('h1', {}, 'Paralleela'), el('p', { class: 'muted' }, 'Pick a game to play against the engine'), el('div', { class: 'picker-games' }, ...links)));
}

const root = document.getElementById('app')!;
const params = new URLSearchParams(location.search);
const game = params.get('game');
log(`crossOriginIsolated: ${crossOriginIsolated}`);
if (game === 'chess') renderGame(root, chessUi(startFromUrl(params)));
else if (game === 'connect4') renderGame(root, connect4Ui);
else renderPicker(root);
