import { ChessState, type Side } from '../src/index.js';
import { createBoard, drawArrows, drawBoard, openPromotionPicker } from './board';
import type { GameState, Rules } from './controller';
import { el } from './dom';
import type { GameBoard, GameUi } from './game';
import { parseGame } from './pgn';
import { boardSearch, topMoves } from './report';

const rules: Rules<ChessState> = {
  initial: () => ChessState.initial(),
  rewind: (position, plies) => ChessState.fromSnapshot({ startFen: position.snapshot().startFen, moves: position.history().slice(0, plies) }),
  legalMove(position, move) {
    try {
      const legal = position.findLegalMove(move);
      return legal && { id: legal.id, label: legal.san };
    } catch {
      return undefined;
    }
  },
};

export function chessUi(start?: ChessState): GameUi<ChessState> {
  return {
    game: 'chess',
    rules,
    sides: { w: 'White', b: 'Black' },
    ...(start ? { start } : {}),
    flippable: true,
    request: (position) => ({ game: 'chess', start: position.snapshot() }),
    mountBoard,
    describe(result, wins) {
      if (result.kind === 'checkmate') return `Checkmate, ${wins(result.winner)} (${result.winner === 'w' ? '1-0' : '0-1'})`;
      return result.kind === 'draw' ? `Draw: ${result.reasons.join(', ')} (1/2-1/2)` : 'Game over';
    },
    firstMoveNumber: (position) => Number(position.fen().split(' ')[5]) || 1,
    loader: {
      summary: 'Load PGN / FEN',
      placeholder: 'Paste a PGN or a FEN',
      parse(text) {
        const { position, sans } = parseGame(text);
        return { position, labels: sans };
      },
    },
  };
}

// chessground, with lichess's promotion picker when a move to the last rank has several pieces to choose from
function mountBoard(container: HTMLElement, onMove: (move: string) => void): GameBoard<ChessState> {
  const element = el('div', { class: 'board' });
  container.append(element);
  let drawn: { state: GameState<ChessState>; canMove: boolean; bottom: Side } | null = null;
  let cancelPromotion: (() => void) | null = null;

  const board = createBoard(element, (from, to) => {
    if (!drawn) return;
    const position = drawn.state.position;
    const candidates = position.legalMoves().filter((move) => move.from === from && move.to === to);
    const [first] = candidates;
    if (!first) return redraw();
    if (candidates.length === 1) return onMove(first.id);
    cancelPromotion = openPromotionPicker(container, first.to, position.sideToMove, drawn.bottom, (piece) => {
      cancelPromotion = null;
      const chosen = candidates.find((move) => move.promotion === piece);
      if (chosen) onMove(chosen.id);
      else redraw();
    });
  });

  function redraw(): void {
    if (!drawn) return;
    const { state, canMove, bottom } = drawn;
    drawBoard(board, state.position, state.human === 'both' ? 'both' : (state.human ?? 'w'), canMove, bottom);
    const search = boardSearch(state);
    const arrows = search ? topMoves(state.rules, search).filter((move) => move.share !== null && move.share > 0) : [];
    drawArrows(board, arrows.map((move, i) => ({ from: move.move.slice(0, 2), to: move.move.slice(2, 4), best: i === 0 })));
  }

  return {
    draw(state, canMove, bottom) {
      drawn = { state, canMove, bottom };
      redraw();
    },
    cancel: () => cancelPromotion?.(),
  };
}
