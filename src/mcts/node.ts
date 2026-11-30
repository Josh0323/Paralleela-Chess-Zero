// A node exists only once it is expanded or known to be terminal
// Node identity is the move history, never the FEN, so transpositions stay separate nodes

import type { MoveId } from '../chess/move.js';
import type { ChessState, GameStatus } from '../chess/state.js';
import type { Evaluator, Wdl } from '../engine/contract.js';
import { initialEdgeStats, type EdgeStats } from '../search/edge.js';
import { terminalValue, type PerspectiveValue } from '../search/value.js';
import { readEvaluation, type LeafEvaluation } from './evaluation.js';

// Not frozen: stats and child are reassigned at commit time, by plain assignments that cannot throw
export interface TreeEdge {
  readonly action: MoveId;
  stats: EdgeStats;
  /** null exactly when stats.visits is 0 */
  child: SearchNode | null;
}

export interface ExpandedNode {
  readonly kind: 'expanded';
  readonly state: ChessState;
  readonly wdl: Wdl;
  /** w − l, for state.sideToMove */
  readonly value: PerspectiveValue;
  /** In legalMoveIds() order */
  readonly edges: readonly TreeEdge[];
}

export interface TerminalNode {
  readonly kind: 'terminal';
  readonly state: ChessState;
  readonly terminal: PerspectiveValue;
}

export type SearchNode = ExpandedNode | TerminalNode;

export interface ReadonlyTreeEdge {
  readonly action: MoveId;
  readonly stats: EdgeStats;
  readonly child: ReadonlySearchNode | null;
}

export interface ReadonlyExpandedNode extends Omit<ExpandedNode, 'edges'> {
  readonly edges: readonly ReadonlyTreeEdge[];
}

export type ReadonlySearchNode = ReadonlyExpandedNode | TerminalNode;

// For the invariant checker; the stats, states and values are shared because they are immutable
export function frozenCopy(node: SearchNode): ReadonlySearchNode {
  if (node.kind === 'terminal') return node;
  return Object.freeze({
    kind: node.kind,
    state: node.state,
    wdl: node.wdl,
    value: node.value,
    edges: Object.freeze(
      node.edges.map((edge) =>
        Object.freeze({ action: edge.action, stats: edge.stats, child: edge.child === null ? null : frozenCopy(edge.child) }),
      ),
    ),
  });
}

// The node is not attached to any tree, so a failed evaluation leaves every tree unchanged
export async function prepareNode(state: ChessState, evaluator: Evaluator): Promise<SearchNode> {
  const status = state.status();
  if (status.kind !== 'ongoing') return terminalNode(state, status);
  return expandedNode(state, await readEvaluation(state, evaluator));
}

export function terminalNode(state: ChessState, status: GameStatus): TerminalNode {
  return Object.freeze({ kind: 'terminal', state, terminal: terminalValue(status, state.sideToMove) });
}

// Every legal move gets an edge, including moves with prior 0
export function expandedNode(state: ChessState, evaluation: LeafEvaluation): ExpandedNode {
  const edges = state.legalMoveIds().map(
    (action, i): TreeEdge => ({ action, stats: initialEdgeStats(evaluation.priors[i]!), child: null }),
  );
  return Object.freeze({
    kind: 'expanded',
    state,
    wdl: evaluation.wdl,
    value: Object.freeze({ value: evaluation.value, player: state.sideToMove }),
    edges: Object.freeze(edges),
  });
}
