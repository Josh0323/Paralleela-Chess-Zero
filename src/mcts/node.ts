/**
 * Internal tree nodes of the serial search
 *
 * A node exists only once it is expanded or classified as terminal, so no node is ever created but unexpanded
 * Node identity is the node's ChessState history, never its FEN, so transpositions stay separate nodes
 * None of these types is exported from the package; callers see only the plain-data views in report.ts
 */

import type { MoveId } from '../chess/move.js';
import type { ChessState, GameStatus } from '../chess/state.js';
import type { Evaluator, Wdl } from '../engine/contract.js';
import { initialEdgeStats, type EdgeStats } from '../search/edge.js';
import { terminalValue, type PerspectiveValue } from '../search/value.js';
import { readEvaluation, type LeafEvaluation } from './evaluation.js';

/**
 * One edge (s, a) of an expanded node
 *
 * Edges are never frozen: stats and child are reassigned at commit time, and those plain assignments must not be able to throw
 * stats always holds a frozen EdgeStats produced by Stage 1, so its fields are never edited in place
 */
export interface TreeEdge {
  readonly action: MoveId;
  stats: EdgeStats;
  /** null exactly when stats.visits is 0 */
  child: SearchNode | null;
}

/** An ongoing position that has been evaluated once and given one edge per legal move */
export interface ExpandedNode {
  readonly kind: 'expanded';
  readonly state: ChessState;
  readonly wdl: Wdl;
  /** w − l, for state.sideToMove */
  readonly value: PerspectiveValue;
  /** In legalMoveIds() order, with fixed length */
  readonly edges: readonly TreeEdge[];
}

/** A finished position, scored by the rules and never by the evaluator */
export interface TerminalNode {
  readonly kind: 'terminal';
  readonly state: ChessState;
  /** terminalValue(status, sideToMove), computed once and reused on every revisit */
  readonly terminal: PerspectiveValue;
}

export type SearchNode = ExpandedNode | TerminalNode;

/** A tree edge that cannot be reassigned; the invariant checker receives only these */
export interface ReadonlyTreeEdge {
  readonly action: MoveId;
  readonly stats: EdgeStats;
  readonly child: ReadonlySearchNode | null;
}

export interface ReadonlyExpandedNode extends Omit<ExpandedNode, 'edges'> {
  readonly edges: readonly ReadonlyTreeEdge[];
}

/** A whole subtree that cannot be changed, as handed to the invariant checker; a live SearchNode is also assignable to it */
export type ReadonlySearchNode = ReadonlyExpandedNode | TerminalNode;

/**
 * A deep-frozen structural copy of a live subtree
 *
 * Every node and edge is copied and frozen; the statistics, states, values, and WDLs are shared, since they are already immutable
 * Sharing the statistics keeps the copy faithful for the checker, which inspects those exact objects (I7)
 */
export function frozenCopy(node: SearchNode): ReadonlySearchNode {
  // Terminal nodes are frozen when created and hold no mutable parts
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

/**
 * Builds a detached node for a state, evaluating it only if the game is ongoing
 *
 * The result is not attached to any tree, so a failure here leaves every tree unchanged
 * Every legal move gets an edge, including moves with prior 0, as AGZ creates edges "for all legal actions"
 *
 * @throws any readEvaluation error for an ongoing state
 */
export async function prepareNode(state: ChessState, evaluator: Evaluator): Promise<SearchNode> {
  const status = state.status();
  if (status.kind !== 'ongoing') return terminalNode(state, status);
  return expandedNode(state, await readEvaluation(state, evaluator));
}

export function terminalNode(state: ChessState, status: GameStatus): TerminalNode {
  return Object.freeze({ kind: 'terminal', state, terminal: terminalValue(status, state.sideToMove) });
}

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
