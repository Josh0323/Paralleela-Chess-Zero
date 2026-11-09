/**
 * Value perspective, terminal scoring, and alternating-sign backup
 *
 * Convention used throughout the search: a value is from the perspective of the player to move at the state it describes
 * Chess passes the move to the opponent on every ply, so a value v for one player is −v for the other in this zero-sum game
 * AGZ's backup text (preprint p. 26) writes W(s_t,a_t) ← W(s_t,a_t) + v with no explicit sign, and its sign convention is not stated
 * AZG MCTS.py makes the negation explicit by returning −v at every level (lines 81, 102, and 136), which this module follows
 */

import type { Color } from '../chess/types.js';
import type { GameStatus } from '../chess/state.js';
import { applyEdgeBackup, assertEdgeStats, type EdgeStats } from './edge.js';
import { SearchError, assertUnitValue } from './errors.js';

/** A value in [-1, 1] tagged with the player whose perspective it expresses */
export interface PerspectiveValue {
  readonly value: number;
  /** The player to move at the evaluated state */
  readonly player: Color;
}

/** One edge on a root-to-leaf path, tagged with the player to move at its parent state */
export interface PathEdge {
  readonly stats: EdgeStats;
  readonly player: Color;
}

/**
 * Exact value of a terminal position for the player to move there
 *
 * AZ17 scores a finished game as −1 for a loss, 0 for a draw, and +1 for a win
 * A checkmated player is always the player to move, so checkmate is −1 from that perspective
 * Every draw reason reported by GameStatus is 0, including claimable draws, whose status as terminal is still an open Stage 2 decision
 * AGZ Methods › Domain Knowledge item 1 (preprint p. 22) uses the rules to score simulations that reach a terminal state, with no network call
 *
 * @param status - Terminal classification from ChessState.status()
 * @param sideToMove - ChessState.sideToMove of the same position
 * @throws SearchError with code 'not-terminal' for an ongoing game
 * @throws SearchError with code 'ambiguous-perspective' if the side to move is also reported as the winner
 */
export function terminalValue(status: GameStatus, sideToMove: Color): PerspectiveValue {
  assertColor(sideToMove, 'sideToMove');
  switch (status.kind) {
    case 'checkmate':
      if (status.winner === sideToMove) {
        throw new SearchError('ambiguous-perspective', `The side to move (${sideToMove}) cannot be the side that delivered checkmate`);
      }
      return Object.freeze({ value: -1, player: sideToMove });
    case 'draw':
      return Object.freeze({ value: 0, player: sideToMove });
    case 'ongoing':
      throw new SearchError('not-terminal', 'An ongoing position has no exact terminal value');
    default:
      throw new SearchError('not-terminal', `Unknown game status ${JSON.stringify(status)}`);
  }
}

/**
 * Re-expresses a value for another player
 *
 * The same player keeps v, and the opponent receives −v
 * Zero is returned as +0 rather than −0, so a drawn backup never stores a negative zero
 *
 * @throws SearchError with code 'invalid-value', 'invalid-number', or 'ambiguous-perspective'
 */
export function valueForPlayer(value: PerspectiveValue, player: Color): number {
  assertPerspectiveValue(value);
  assertColor(player, 'player');
  if (value.value === 0) return 0;
  return value.player === player ? value.value : -value.value;
}

/**
 * Backs up one leaf value along a root-to-leaf path and returns the updated statistics
 *
 * Input: path[t] is edge (s_t, a_t) tagged with the player to move at s_t, ordered from the root, and leaf is the value of s_L
 * The leaf value is untransformed, expressed for the player to move at the leaf, as returned by an evaluator or by terminalValue
 * Each edge receives valueForPlayer(leaf, path[t].player), which is the leaf value from that edge's parent perspective
 * For alternating players this equals (−1)^(L−t) · v, so the edge just above the leaf always receives −v
 *
 * The players must alternate along the path and the leaf player must be the opponent of the last edge's player
 * Requiring explicit colors makes a missing or doubled sign inversion impossible to express rather than merely unlikely
 *
 * @param path - Nonempty root-to-leaf edges, not modified
 * @param leaf - Leaf value in [-1, 1] from the leaf player's perspective
 * @returns New frozen statistics, root first, each with N increased by exactly 1
 * @throws SearchError with code 'empty-path', 'ambiguous-perspective', 'invalid-value', or any EdgeStats code
 */
export function backupPath(path: readonly PathEdge[], leaf: PerspectiveValue): readonly EdgeStats[] {
  if (!Array.isArray(path) || path.length === 0) {
    throw new SearchError('empty-path', 'A backup needs at least one edge; a terminal root has nothing to update');
  }
  assertPerspectiveValue(leaf);
  for (let t = 0; t < path.length; t++) {
    const edge = path[t]!;
    assertColor(edge.player, `Player at path index ${t}`);
    assertEdgeStats(edge.stats);
    const next = t + 1 < path.length ? path[t + 1]!.player : leaf.player;
    if (next === edge.player) {
      throw new SearchError('ambiguous-perspective', `Players must alternate, but index ${t} and its child both have ${edge.player} to move`);
    }
  }
  return Object.freeze(path.map((edge) => applyEdgeBackup(edge.stats, valueForPlayer(leaf, edge.player))));
}

function assertPerspectiveValue(value: unknown): asserts value is PerspectiveValue {
  if (typeof value !== 'object' || value === null) {
    throw new SearchError('ambiguous-perspective', 'A value must be an object naming its player');
  }
  const raw = value as { value?: unknown; player?: unknown };
  assertColor(raw.player, 'Value perspective');
  assertUnitValue(raw.value, 'Value');
}

function assertColor(value: unknown, what: string): asserts value is Color {
  if (value !== 'w' && value !== 'b') {
    throw new SearchError('ambiguous-perspective', `${what} must be 'w' or 'b', received ${String(value)}`);
  }
}
