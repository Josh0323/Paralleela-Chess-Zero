import type { Side } from '../src/index.js';
import type { Wdl } from '../src/engine/contract.js';
import type { EngineProgressReport, EngineReport, LastSearch, Position, Rules } from './controller';
import { el } from './dom';

const TOP_MOVES_SHOWN = 6;

export interface TopMove {
  readonly move: string;
  readonly label: string;
  /** Share of root visits, or null when the search reported no visits */
  readonly share: number | null;
  readonly q: number;
  readonly prior: number;
}

function labelOf<P extends Position>(rules: Rules<P>, position: P, move: string): string {
  return rules.legalMove(position, move)?.label ?? move;
}

export function topMoves<P extends Position>(rules: Rules<P>, { root, report }: LastSearch<P>, count = 3): TopMove[] {
  const total = report.children.reduce((sum, child) => sum + child.visits, 0);
  return [...report.children]
    .sort((a, b) => b.visits - a.visits || b.prior - a.prior)
    .slice(0, count)
    .map((child) => ({
      move: child.move,
      label: labelOf(rules, root, child.move),
      share: total > 0 ? child.visits / total : null,
      q: child.q,
      prior: child.prior,
    }));
}

function nodesPerSecond(report: EngineReport | EngineProgressReport): number | null {
  return report.timeMs > 0 ? report.nodes / (report.timeMs / 1000) : null;
}

export interface SearchInfo {
  readonly table: HTMLElement;
  readonly nodes: number;
  readonly nps: number | null;
}

export function searchInfo<P extends Position>(rules: Rules<P>, search: LastSearch<P>, count = TOP_MOVES_SHOWN): SearchInfo {
  const { report } = search;
  return { table: topMovesTable(topMoves(rules, search, count), count), nodes: report.nodes, nps: nodesPerSecond(report) };
}

// Always `count` rows, padded with placeholders, so the panel keeps its size before a search and when there are few moves
export function topMovesTable(moves: readonly TopMove[], count = TOP_MOVES_SHOWN): HTMLElement {
  const rows = Array.from({ length: count }, (_, i) => {
    const move = moves[i];
    if (!move) return el('tr', { class: 'placeholder' }, ...Array.from({ length: 4 }, () => el('td', {}, '–')));
    return el(
      'tr',
      i === 0 ? { class: 'best' } : {},
      el('td', {}, move.label),
      el('td', {}, move.share === null ? '–' : percent(move.share)),
      el('td', {}, signed(move.q)),
      el('td', {}, percent(move.prior)),
    );
  });
  return el(
    'table',
    { class: 'top-moves' },
    el(
      'thead',
      {},
      el(
        'tr',
        {},
        el('th', {}, 'Move'),
        el('th', { title: 'Share of the root’s visits' }, 'Visits'),
        el('th', { title: 'Average value for the side to move, from −1 (loss) to +1 (win)' }, 'Q'),
        el('th', { title: 'Network prior' }, 'P'),
      ),
    ),
    el('tbody', {}, ...rows),
  );
}

// Arrows for whichever search currently applies to the board: the caller picks that search (running, waiting to be
// played, or the last decision while it's still current) and passes null once none of those apply
export function arrowMoves<P extends Position>(search: LastSearch<P> | null, count = 3): { from: string; to: string; best: boolean }[] {
  if (!search) return [];
  const total = search.report.children.reduce((sum, child) => sum + child.visits, 0);
  return [...search.report.children]
    .sort((a, b) => b.visits - a.visits || b.prior - a.prior)
    .slice(0, count)
    .filter(() => total > 0)
    .map((child, i) => ({ from: child.move.slice(0, 2), to: child.move.slice(2, 4), best: i === 0 }));
}

export interface SideWdl {
  readonly w: number;
  readonly draw: number;
  readonly b: number;
}

// Reorders the side-to-move WDL by fixed side
export function sideWdl(wdl: Wdl, sideToMove: Side): SideWdl {
  const [w, b] = sideToMove === 'w' ? [wdl.w, wdl.l] : [wdl.l, wdl.w];
  return { w, draw: wdl.d, b };
}

export function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function signed(value: number): string {
  return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`;
}
