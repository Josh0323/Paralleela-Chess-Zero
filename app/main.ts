import './style.css';
import { renderGame } from './game';
import { log } from './log';
import { renderSetup } from './setup';

const app = document.getElementById('app')!;

function showSetup(): void {
  renderSetup(app, ({ settings, engine }) => {
    renderGame(app, { settings, engine, onExit: showSetup });
  });
}

log(`crossOriginIsolated: ${crossOriginIsolated}`);
showSetup();
