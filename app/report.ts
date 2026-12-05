import type { ChessState, Color, MoveId } from '../src/index.js';
import type { Wdl } from '../src/engine/contract.js';
import { currentAnalysis, type EngineProgressReport, type EngineReport, type GameState } from './controller';

export interface WhiteWdl {
  readonly white: number;
  readonly draw: number;
  readonly black: number;
}

export interface TopMove {
  readonly move: MoveId;
  readonly san: string;
  /** Share of root visits, or null when the search reported no visits */
  readonly share: number | null;
  readonly q: number;
  readonly prior: number;
}

export function wdlForWhite(wdl: Wdl, sideToMove: Color): WhiteWdl {
  return sideToMove === 'w' ? { white: wdl.w, draw: wdl.d, black: wdl.l } : { white: wdl.l, draw: wdl.d, black: wdl.w };
}

export function sanOf(position: ChessState, move: string): string {
  try {
    return position.findLegalMove(move)?.san ?? move;
  } catch {
    return move;
  }
}

export function topMoves(root: ChessState, report: EngineReport | EngineProgressReport, count = 3): TopMove[] {
  const total = report.children.reduce((sum, child) => sum + child.visits, 0);
  return [...report.children]
    .sort((a, b) => b.visits - a.visits || b.prior - a.prior)
    .slice(0, count)
    .map((child) => ({
      move: child.move,
      san: sanOf(root, child.move),
      share: total > 0 ? child.visits / total : null,
      q: child.q,
      prior: child.prior,
    }));
}

export function nodesPerSecond(report: EngineReport | EngineProgressReport): number | null {
  return report.timeMs > 0 ? report.nodes / (report.timeMs / 1000) : null;
}

// In analysis, arrows show the engine's view of the current position
// Otherwise they describe the engine's last decision, so they show only until the human replies
export function arrowMoves(state: GameState): { from: string; to: string; best: boolean }[] {
  const search = state.human === 'both' ? currentAnalysis(state) : state.lastSearch;
  if (!search || (state.human !== 'both' && state.position.ply !== search.root.ply + 1)) return [];
  return topMoves(search.root, search.report)
    .filter((move) => move.share !== null && move.share > 0)
    .map((move, i) => ({ from: move.move.slice(0, 2), to: move.move.slice(2, 4), best: i === 0 }));
}
