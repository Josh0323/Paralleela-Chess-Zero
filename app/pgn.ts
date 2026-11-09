import { Chess } from 'chess.js';

import { resultScore, type GameState } from './controller';

export function toPgn(state: GameState, players: { white: string; black: string }, date = new Date()): string {
  const game = new Chess(state.position.startFen);
  for (const id of state.position.history()) {
    const move = { from: id.slice(0, 2), to: id.slice(2, 4) };
    game.move(id.length > 4 ? { ...move, promotion: id.slice(4) } : move);
  }
  const pad = (n: number) => String(n).padStart(2, '0');
  game.setHeader('Event', 'Paralleela Chess Zero');
  game.setHeader('Date', `${date.getFullYear()}.${pad(date.getMonth() + 1)}.${pad(date.getDate())}`);
  game.setHeader('White', players.white);
  game.setHeader('Black', players.black);
  game.setHeader('Result', state.turn.kind === 'over' ? resultScore(state.turn.result) : '*');
  return game.pgn();
}
