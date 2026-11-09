import './style.css';
import { log } from './log';
import { renderSetup } from './setup';

const app = document.getElementById('app')!;

function showSetup(): void {
  renderSetup(app, ({ settings, engine }) => {
    log(`Start: ${JSON.stringify({ settings, engine })}`);
  });
}

log(`crossOriginIsolated: ${crossOriginIsolated}`);
showSetup();
