import type { Color, PromotionPiece, Square } from '../src/index.js';
import { el } from './dom';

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
