import './style.css';
import { chessUi } from './chess';
import { connect4Ui } from './connect4';
import { renderGame } from './game';
import type { Game } from './models';

// The nav swaps games in place; leaving one shuts its engines down
const root = document.getElementById('app')!;
const links = document.querySelectorAll<HTMLAnchorElement>('.top-nav a');
let current: Game | null = null;
let teardown = (): void => {};

function show(game: Game): void {
  if (game === current) return;
  teardown();
  current = game;
  for (const link of links) {
    if (link.dataset['game'] === game) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  teardown = game === 'connect4' ? renderGame(root, connect4Ui) : renderGame(root, chessUi());
}

for (const link of links) {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    show(link.dataset['game'] as Game);
  });
}
show('chess');
