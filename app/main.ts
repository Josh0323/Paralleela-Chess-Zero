import './style.css';
import { ChessState } from '../src/index.js';
import { errorMessage } from './engine/host';
import { renderGame } from './game';
import { log } from './log';
import { renderSetup } from './setup';

const app = document.getElementById('app')!;
const start = startFromUrl();

function showSetup(): void {
  renderSetup(app, ({ settings, engine }) => {
    renderGame(app, { settings, engine, onExit: showSetup, ...(start ? { start } : {}) });
  });
}

// ?fen=<FEN> starts every game from that position, for debugging
function startFromUrl(): ChessState | undefined {
  const fen = new URLSearchParams(location.search).get('fen');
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

log(`crossOriginIsolated: ${crossOriginIsolated}`);
showSetup();
