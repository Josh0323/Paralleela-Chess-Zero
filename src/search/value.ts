// A value is from the perspective of the player to move at the state it describes; the opponent sees −v

import type { Color } from '../chess/types.js';
import type { GameStatus } from '../chess/state.js';
import { applyEdgeBackup, assertEdgeStats, type EdgeStats } from './edge.js';
import { SearchError, assertUnitValue } from './errors.js';

export interface PerspectiveValue {
  readonly value: number;
  readonly player: Color;
}

export interface PathEdge {
  readonly stats: EdgeStats;
  /** The player to move at the edge's parent state */
  readonly player: Color;
}

// Checkmate is −1 for the side to move, which is the mated side; every draw is 0, including claimable ones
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

// Returns +0 rather than −0, so a drawn backup never stores a negative zero
export function valueForPlayer(value: PerspectiveValue, player: Color): number {
  assertPerspectiveValue(value);
  assertColor(player, 'player');
  if (value.value === 0) return 0;
  return value.player === player ? value.value : -value.value;
}

// Each edge gets the leaf value from its parent player's perspective, so the edge just above the leaf gets −v
// Explicit colors make a missing or doubled sign flip impossible to express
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
