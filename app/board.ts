import { Chessground } from '@lichess-org/chessground';
import type { Api } from '@lichess-org/chessground/api';
import type { Color as CgColor, Key } from '@lichess-org/chessground/types';
import '@lichess-org/chessground/assets/chessground.base.css';
import '@lichess-org/chessground/assets/chessground.brown.css';
import '@lichess-org/chessground/assets/chessground.cburnett.css';

import type { ChessState, Color } from '../src/index.js';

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
