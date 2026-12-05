import type { ChessState, Color, MoveId } from '../src/index.js';
import type { Wdl } from '../src/engine/contract.js';
import { currentAnalysis, type EngineProgressReport, type EngineReport, type GameState, type LastSearch } from './controller';
import { el } from './dom';

const TOP_MOVES_SHOWN = 16;

interface WhiteWdl {
  readonly white: number;
  readonly draw: number;
  readonly black: number;
}

interface TopMove {
  readonly move: MoveId;
  readonly san: string;
  /** Share of root visits, or null when the search reported no visits */
  readonly share: number | null;
  readonly q: number;
  readonly prior: number;
}

function wdlForWhite(wdl: Wdl, sideToMove: Color): WhiteWdl {
  return sideToMove === 'w' ? { white: wdl.w, draw: wdl.d, black: wdl.l } : { white: wdl.l, draw: wdl.d, black: wdl.w };
}

function sanOf(position: ChessState, move: string): string {
  try {
    return position.findLegalMove(move)?.san ?? move;
  } catch {
    return move;
  }
}

function topMoves(root: ChessState, report: EngineReport | EngineProgressReport, count = 3): TopMove[] {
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

function nodesPerSecond(report: EngineReport | EngineProgressReport): number | null {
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

export function engineInfo(state: GameState): HTMLElement[] {
  if (state.human === 'both') {
    const analysis = currentAnalysis(state);
    if (!analysis) return [el('p', { class: 'muted' }, state.turn.kind === 'over' ? 'The game is over in this position.' : 'Analysing…')];
    return searchInfo(analysis, 'Best');
  }
  if (!state.lastSearch) return [el('p', { class: 'muted' }, 'No engine move yet.')];
  return searchInfo(state.lastSearch, 'Played');
}

function searchInfo({ root, report }: LastSearch, label: string): HTMLElement[] {
  const nps = nodesPerSecond(report);
  const rows = topMoves(root, report, TOP_MOVES_SHOWN).map((move) =>
    el(
      'tr',
      {},
      el('td', {}, move.san),
      el('td', {}, move.share === null ? '–' : percent(move.share)),
      el('td', {}, signed(move.q)),
      el('td', {}, percent(move.prior)),
    ),
  );
  return [
    el('div', {}, `${label} `, el('strong', {}, sanOf(root, report.move))),
    report.rootWdl ? wdlBar(wdlForWhite(report.rootWdl, root.sideToMove)) : el('div', { class: 'muted' }, 'No W/D/L'),
    el(
      'div',
      { class: 'muted' },
      `${report.nodes.toLocaleString()} nodes · ${duration(report.timeMs)} · ${nps === null ? '–' : `${Math.round(nps).toLocaleString()} nodes/s`}`,
    ),
    el(
      'table',
      { class: 'top-moves' },
      el('thead', {}, el('tr', {}, el('th', {}, 'Move'), el('th', {}, 'Visits'), el('th', {}, 'Q'), el('th', {}, 'P'))),
      el('tbody', {}, ...rows),
    ),
  ];
}

function wdlBar({ white, draw, black }: WhiteWdl): HTMLElement {
  const bar = el('div', { class: 'wdl-bar' });
  for (const [kind, value] of [['white', white], ['draw', draw], ['black', black]] as const) {
    const segment = el('span', { class: kind });
    segment.style.width = `${value * 100}%`;
    bar.append(segment);
  }
  return el('div', {}, bar, el('div', { class: 'muted' }, `White ${percent(white)} · Draw ${percent(draw)} · Black ${percent(black)}`));
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function signed(value: number): string {
  return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`;
}

function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}
