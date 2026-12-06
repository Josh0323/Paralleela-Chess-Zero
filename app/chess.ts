import { ChessState, type DrawReason, type Side } from '../src/index.js';
import { createBoard, drawArrows, drawBoard, openPromotionPicker } from './board';
import type { GameState, LastSearch, Rules } from './controller';
import { el } from './dom';
import type { GameBoard, GameUi } from './game';
import { formatPgn, parseGame } from './pgn';
import { arrowMoves } from './report';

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

const SIDES = { w: 'White', b: 'Black' } as const;
const DRAW_REASONS: Readonly<Record<DrawReason, string>> = {
  stalemate: 'stalemate',
  'insufficient-material': 'insufficient material',
  'threefold-repetition': 'threefold repetition',
  'fifty-move-rule': 'the fifty-move rule',
};

export function chessUi(start?: ChessState): GameUi<ChessState> {
  return {
    game: 'chess',
    rules,
    sides: SIDES,
    ...(start ? { start } : {}),
    flippable: true,
    request: (position) => ({ game: 'chess', start: position.snapshot() }),
    mountBoard,
    firstMoveNumber,
    describe(result) {
      if (result.kind === 'checkmate') return `Checkmate, ${SIDES[result.winner]} wins (${result.winner === 'w' ? '1-0' : '0-1'})`;
      return result.kind === 'draw' ? `Draw by ${result.reasons.map((reason) => DRAW_REASONS[reason]).join(', ')} (½-½)` : '';
    },
    loader: {
      kind: 'position-game',
      positionLabel: 'FEN',
      positionPlaceholder: 'Paste a FEN',
      gameLabel: 'PGN',
      gamePlaceholder: 'Paste a PGN',
      serializePosition: (position) => position.fen(),
      serializeGame: (labels, start) => formatPgn(labels, firstMoveNumber(start), start.sideToMove === 'b'),
      parse(text) {
        const { position, sans } = parseGame(text);
        return { position, labels: sans };
      },
    },
  };
}

function firstMoveNumber(position: ChessState): number {
  return Number(position.fen().split(' ')[5]) || 1;
}

// chessground, with lichess's promotion picker when a move to the last rank has several pieces to choose from
function mountBoard(container: HTMLElement, onMove: (move: string) => void): GameBoard<ChessState> {
  const element = el('div', { class: 'board' });
  container.append(element);
  let drawn: { state: GameState<ChessState>; canMove: boolean; bottom: Side; search: LastSearch<ChessState> | null } | null = null;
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
    const { state, canMove, bottom, search } = drawn;
    drawBoard(board, state.position, 'both', canMove, bottom);
    drawArrows(board, arrowMoves(search));
  }

  return {
    draw(state, canMove, bottom, search) {
      drawn = { state, canMove, bottom, search };
      redraw();
    },
    cancel: () => cancelPromotion?.(),
  };
}
