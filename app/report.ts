import type { Side } from '../src/index.js';
import type { Wdl } from '../src/engine/contract.js';
import { currentAnalysis, type EngineProgressReport, type EngineReport, type GameState, type LastSearch, type Position, type Rules } from './controller';
import { el } from './dom';

const TOP_MOVES_SHOWN = 16;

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

// The search the board shows: in analysis the engine's view of the current position, otherwise its last decision until the
// human replies
export function boardSearch<P extends Position>(state: GameState<P>): LastSearch<P> | null {
  const search = state.human === 'both' ? currentAnalysis(state) : state.lastSearch;
  if (!search || (state.human !== 'both' && state.position.ply !== search.root.ply + 1)) return null;
  return search;
}

export function engineInfo<P extends Position>(state: GameState<P>, sides: Readonly<Record<Side, string>>): HTMLElement[] {
  if (state.human === 'both') {
    const analysis = currentAnalysis(state);
    if (!analysis) return [el('p', { class: 'muted' }, state.turn.kind === 'over' ? 'The game is over in this position.' : 'Analysing…')];
    return searchInfo(state.rules, analysis, 'Best', sides);
  }
  if (!state.lastSearch) return [el('p', { class: 'muted' }, 'No engine move yet.')];
  return searchInfo(state.rules, state.lastSearch, 'Played', sides);
}

function searchInfo<P extends Position>(rules: Rules<P>, search: LastSearch<P>, label: string, sides: Readonly<Record<Side, string>>): HTMLElement[] {
  const { root, report } = search;
  const nps = nodesPerSecond(report);
  const rows = topMoves(rules, search, TOP_MOVES_SHOWN).map((move) =>
    el(
      'tr',
      {},
      el('td', {}, move.label),
      el('td', {}, move.share === null ? '–' : percent(move.share)),
      el('td', {}, signed(move.q)),
      el('td', {}, percent(move.prior)),
    ),
  );
  return [
    el('div', {}, `${label} `, el('strong', {}, labelOf(rules, root, report.move))),
    report.rootWdl ? wdlBar(report.rootWdl, root.sideToMove, sides) : el('div', { class: 'muted' }, 'No W/D/L'),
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

// From the first player's side, whoever is to move
function wdlBar(wdl: Wdl, sideToMove: Side, sides: Readonly<Record<Side, string>>): HTMLElement {
  const [first, second] = sideToMove === 'w' ? [wdl.w, wdl.l] : [wdl.l, wdl.w];
  const bar = el('div', { class: 'wdl-bar' });
  for (const [kind, value] of [['w', first], ['draw', wdl.d], ['b', second]] as const) {
    const segment = el('span', { class: kind });
    segment.style.width = `${value * 100}%`;
    bar.append(segment);
  }
  return el('div', {}, bar, el('div', { class: 'muted' }, `${sides.w} ${percent(first)} · Draw ${percent(wdl.d)} · ${sides.b} ${percent(second)}`));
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
