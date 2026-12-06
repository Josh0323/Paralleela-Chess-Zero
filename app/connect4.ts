import { Connect4State } from '../src/index.js';
import { COLUMNS, ROWS } from '../src/connect4/state.js';
import type { Rules } from './controller';
import { el } from './dom';
import type { GameBoard, GameUi } from './game';
import { topMoves } from './report';

const rules: Rules<Connect4State> = {
  initial: () => Connect4State.initial(),
  rewind: (position, plies) => Connect4State.fromMoves(position.history().slice(0, plies).join('')),
  legalMove: (position, move) => (position.legalMoveIds().includes(move) ? { id: move, label: move } : undefined),
};

export const connect4Ui: GameUi<Connect4State> = {
  game: 'connect4',
  rules,
  sides: { w: 'Red', b: 'Yellow' },
  flippable: false,
  request: (position) => ({ game: 'connect4', moves: position.history().join('') }),
  mountBoard,
  firstMoveNumber: () => 1,
  describe(result) {
    if (result.kind === 'win') return `Four in a row, ${result.winner === 'w' ? 'Red' : 'Yellow'} wins`;
    return result.kind === 'draw' ? 'Draw, the board is full' : '';
  },
  loader: {
    kind: 'single',
    summary: 'Load moves',
    placeholder: 'The columns played from 1 (left) to 7, e.g. 4453',
    parse(text) {
      const moves = text.replace(/\s+/g, '');
      if (moves === '') throw new Error('Type the columns played, e.g. 4453');
      return { position: Connect4State.fromMoves(moves), labels: [...moves] };
    },
  },
};

// Seven column buttons of six cells, bottom row first; above them, the share of the shown search's visits per column
function mountBoard(container: HTMLElement, onMove: (move: string) => void): GameBoard<Connect4State> {
  const shares = Array.from({ length: COLUMNS }, () => el('span', { class: 'c4-share' }));
  const cells: HTMLElement[][] = [];
  const columns = Array.from({ length: COLUMNS }, (_, column) => {
    cells.push(Array.from({ length: ROWS }, () => el('span', { class: 'c4-cell' })));
    const button = el('button', { type: 'button', class: 'c4-column', 'aria-label': `Column ${column + 1}` }, ...cells[column]!);
    button.addEventListener('click', () => onMove(String(column + 1)));
    return button;
  });
  container.append(el('div', { class: 'c4' }, el('div', { class: 'c4-shares' }, ...shares), el('div', { class: 'c4-board' }, ...columns)));

  return {
    draw(state, canMove, _bottom, search) {
      const { position } = state;
      const legal = position.legalMoveIds();
      const history = position.history();
      const last = history.at(-1);
      const lastRow = last === undefined ? -1 : history.filter((move) => move === last).length - 1;
      columns.forEach((button, column) => {
        button.disabled = !canMove || !legal.includes(String(column + 1));
        cells[column]!.forEach((cell, row) => {
          const disc = position.cell(column, row);
          cell.className = `c4-cell${disc === null ? '' : ` ${disc}`}${String(column + 1) === last && row === lastRow ? ' last' : ''}`;
        });
      });
      const top = search ? topMoves(rules, search, COLUMNS) : [];
      shares.forEach((share, column) => {
        const move = top.find((entry) => entry.move === String(column + 1));
        share.textContent = move?.share ? `${Math.round(move.share * 100)}%` : '';
        share.classList.toggle('best', move !== undefined && move === top[0]);
      });
    },
    cancel() {},
  };
}
