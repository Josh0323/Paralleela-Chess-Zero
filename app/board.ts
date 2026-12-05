import { Chessground } from '@lichess-org/chessground';
import type { Api } from '@lichess-org/chessground/api';
import type { Color as CgColor, Key } from '@lichess-org/chessground/types';
import '@lichess-org/chessground/assets/chessground.base.css';
import '@lichess-org/chessground/assets/chessground.brown.css';
import '@lichess-org/chessground/assets/chessground.cburnett.css';

import type { ChessState, Color, PromotionPiece, Square } from '../src/index.js';
import { el } from './dom';

export type { Key };

function cgColor(color: Color): CgColor {
  return color === 'w' ? 'white' : 'black';
}

function legalDests(position: ChessState): Map<Key, Key[]> {
  const dests = new Map<Key, Key[]>();
  for (const move of position.legalMoves()) {
    const list = dests.get(move.from) ?? [];
    if (!list.includes(move.to)) list.push(move.to);
    dests.set(move.from, list);
  }
  return dests;
}

export function createBoard(element: HTMLElement, onMove: (from: Key, to: Key) => void): Api {
  return Chessground(element, {
    movable: { free: false, showDests: true, events: { after: (from, to) => onMove(from, to) } },
    premovable: { enabled: false },
    animation: { enabled: true, duration: 150 },
    highlight: { lastMove: true, check: true },
  });
}

export function drawArrows(board: Api, arrows: readonly { from: string; to: string; best: boolean }[]): void {
  board.setAutoShapes(arrows.map(({ from, to, best }) => ({ orig: from as Key, dest: to as Key, brush: best ? 'green' : 'blue' })));
}

export function drawBoard(board: Api, position: ChessState, human: Color | 'both', canMove: boolean, orientation: Color): void {
  const last = position.history().at(-1);
  board.set({
    fen: position.fen(),
    orientation: cgColor(orientation),
    turnColor: cgColor(position.sideToMove),
    check: position.inCheck(),
    lastMove: last ? [last.slice(0, 2) as Key, last.slice(2, 4) as Key] : [],
    movable: { color: human === 'both' ? 'both' : cgColor(human), dests: canMove ? legalDests(position) : new Map() },
  });
}

const CHOICES: readonly PromotionPiece[] = ['q', 'n', 'r', 'b'];
const ROLE: Readonly<Record<PromotionPiece, string>> = { q: 'queen', n: 'knight', r: 'rook', b: 'bishop' };

// Shows the four pieces in a column on the promotion square, the way lichess does
// Returns a function that cancels the picker
export function openPromotionPicker(
  container: HTMLElement,
  square: Square,
  color: Color,
  orientation: Color,
  onDone: (piece: PromotionPiece | null) => void,
): () => void {
  const file = square.charCodeAt(0) - 97;
  const rank = Number(square[1]) - 1;
  const col = orientation === 'w' ? file : 7 - file;
  const row = orientation === 'w' ? 7 - rank : rank;
  const step = row === 0 ? 1 : -1;

  const overlay = el('div', { class: 'promotion cg-wrap' });
  let open = true;
  const close = (piece: PromotionPiece | null): void => {
    if (!open) return;
    open = false;
    overlay.remove();
    document.removeEventListener('keydown', onKey);
    onDone(piece);
  };
  const onKey = (event: KeyboardEvent): void => {
    if (event.key === 'Escape') close(null);
  };

  CHOICES.forEach((piece, i) => {
    const image = document.createElement('piece');
    image.className = `${ROLE[piece]} ${color === 'w' ? 'white' : 'black'}`;
    const choice = el('button', { type: 'button', class: 'choice', 'aria-label': `Promote to ${ROLE[piece]}` }, image);
    choice.style.left = `${col * 12.5}%`;
    choice.style.top = `${(row + step * i) * 12.5}%`;
    choice.addEventListener('click', (event) => {
      event.stopPropagation();
      close(piece);
    });
    overlay.append(choice);
  });
  overlay.addEventListener('click', () => close(null));
  document.addEventListener('keydown', onKey);
  container.append(overlay);
  overlay.querySelector('button')?.focus();
  return () => close(null);
}
