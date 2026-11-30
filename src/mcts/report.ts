import { compareMoveIds, type MoveId } from '../chess/move.js';
import type { Wdl } from '../engine/contract.js';
import { meanActionValue } from '../search/edge.js';
import type { PerspectiveValue } from '../search/value.js';
import { MctsError } from './errors.js';
import type { ExpandedNode, SearchNode } from './node.js';

export interface RootEdgeStatistics {
  readonly action: MoveId;
  readonly prior: number;
  readonly visits: number;
  readonly totalValue: number;
  /** W / N for visited edges, null for unvisited ones (never unvisitedValue) */
  readonly q: number | null;
}

export interface TreeView {
  readonly history: readonly MoveId[];
  readonly fen: string;
  readonly kind: 'expanded' | 'terminal';
  /** Evaluator value (w − l) or terminal value, for the player to move */
  readonly value: PerspectiveValue;
  /** null for a terminal node, which is never evaluated */
  readonly wdl: Wdl | null;
  readonly edges: readonly TreeViewEdge[];
}

export interface TreeViewEdge {
  readonly action: MoveId;
  readonly prior: number;
  readonly visits: number;
  readonly totalValue: number;
  readonly child: TreeView | null;
}

export function rootStatistics(root: SearchNode): readonly RootEdgeStatistics[] {
  if (root.kind === 'terminal') return Object.freeze([]);
  return Object.freeze(
    root.edges.map(({ action, stats }) =>
      Object.freeze({
        action,
        prior: stats.prior,
        visits: stats.visits,
        totalValue: stats.totalValue,
        q: stats.visits > 0 ? meanActionValue(stats) : null,
      }),
    ),
  );
}

export function visitDistribution(root: SearchNode, simulations: number): ReadonlyMap<MoveId, number> {
  const expanded = requireVisitedRoot(root, simulations, 'A visit distribution');
  let total = 0;
  for (const edge of expanded.edges) total += edge.stats.visits;
  return new Map(expanded.edges.map((edge) => [edge.action, edge.stats.visits / total]));
}

// Requiring a simulation means some edge has N ≥ 1, so an unvisited move is never returned
export function greedyAction(root: SearchNode, simulations: number): MoveId {
  const expanded = requireVisitedRoot(root, simulations, 'A move choice');
  let best = expanded.edges[0]!;
  for (const edge of expanded.edges) {
    if (outranks(edge.stats.visits, edge.stats.prior, edge.action, best.stats.visits, best.stats.prior, best.action)) {
      best = edge;
    }
  }
  return best.action;
}

export function describe(node: SearchNode): TreeView {
  if (node.kind === 'terminal') {
    return Object.freeze({
      history: Object.freeze([...node.state.history()]),
      fen: node.state.fen(),
      kind: 'terminal',
      value: Object.freeze({ value: node.terminal.value, player: node.terminal.player }),
      wdl: null,
      edges: Object.freeze([]),
    });
  }
  return Object.freeze({
    history: Object.freeze([...node.state.history()]),
    fen: node.state.fen(),
    kind: 'expanded',
    value: Object.freeze({ value: node.value.value, player: node.value.player }),
    wdl: Object.freeze({ w: node.wdl.w, d: node.wdl.d, l: node.wdl.l }),
    edges: Object.freeze(
      node.edges.map(({ action, stats, child }) =>
        Object.freeze({
          action,
          prior: stats.prior,
          visits: stats.visits,
          totalValue: stats.totalValue,
          child: child === null ? null : describe(child),
        }),
      ),
    ),
  });
}

// Strict total order on (visits descending, prior descending, MoveId ascending)
function outranks(visitsA: number, priorA: number, actionA: MoveId, visitsB: number, priorB: number, actionB: MoveId): boolean {
  if (visitsA !== visitsB) return visitsA > visitsB;
  if (priorA !== priorB) return priorA > priorB;
  return compareMoveIds(actionA, actionB) < 0;
}

function requireVisitedRoot(root: SearchNode, simulations: number, what: string): ExpandedNode {
  if (root.kind === 'terminal') {
    throw new MctsError('terminal-root', `${what} is undefined for a finished game (${root.state.fen()})`);
  }
  if (simulations === 0) {
    throw new MctsError('no-visits', `${what} needs at least one completed simulation`);
  }
  return root;
}
