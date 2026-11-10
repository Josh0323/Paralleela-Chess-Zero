/**
 * Positions and evaluator scripts for the Stage 2A fixtures F1–F8 (docs/STAGE2A_MCTS_SPEC.md §13)
 *
 * The chess facts were confirmed against the Stage 0 adapter, and every expected number was hand-derived in the specification
 * Values are dyadic rationals, so expected W values are exact and are compared with toBe
 */

import type { MctsOptions } from '../../src/mcts/index.js';
import { deepFreeze } from '../helpers/search.js';
import type { ScriptEntry } from '../helpers/mcts.js';

/** exploration = constant c_puct 1 and unvisitedValue = 0, used by every fixture unless stated otherwise */
export const C1: MctsOptions = deepFreeze({ puct: { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 } });

/** F2: a1a8 is checkmate and every other child is a fifty-move draw */
export const F2_FEN = '7k/8/6K1/8/8/8/8/R7 w - - 99 80';

/** F3: from the initial position, root A is black to move after these moves, and its child f6g8 is a threefold draw */
export const F3_MOVES = ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1'] as const;

/** F4: f1f7 and f1c4 are stalemate, and f1f8 is checkmate */
export const F4_FEN = '7k/8/6K1/8/8/8/8/5Q2 w - - 0 1';

/** F4: stalemate at the root, black to move */
export const F4_STALEMATE_ROOT_FEN = '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1';

/** F4: fool's mate from the initial position, white checkmated and to move */
export const FOOLS_MATE = ['f2f3', 'e7e5', 'g2g4', 'd8h4'] as const;

/** F5: multi-ply backup with alternating signs, keyed by the move path */
export const F5_TABLE: Readonly<Record<string, ScriptEntry>> = deepFreeze({
  '': { priors: { e2e4: 0.75, d2d4: 0.25 }, value: 0 },
  e2e4: { priors: { e7e5: 1 }, value: 0.25 },
  d2d4: { priors: { d7d5: 1 }, value: -0.5 },
  'd2d4 d7d5': { priors: { c2c4: 1 }, value: 0.125 },
  'd2d4 d7d5 c2c4': { priors: { e7e6: 1 }, value: -0.375 },
  'e2e4 e7e5': { priors: { g1f3: 1 }, value: -0.25 },
});

/** F5 WDL variant: d2d4 has w − l = −0.5 with a nonzero draw mass, so every number must match F5 */
export const F5_WDL_TABLE: Readonly<Record<string, ScriptEntry>> = deepFreeze({
  ...F5_TABLE,
  d2d4: { priors: { d7d5: 1 }, value: -0.5, wdl: { w: 0.125, d: 0.25, l: 0.625 } },
});

/** F6: two move orders reach the same position; the depth-3 entries give only a value, so they get uniform priors */
export const F6_TABLE: Readonly<Record<string, ScriptEntry>> = deepFreeze({
  '': { priors: { g1f3: 0.5, b1c3: 0.5 }, value: 0 },
  b1c3: { priors: { g8f6: 1 }, value: 0 },
  g1f3: { priors: { g8f6: 1 }, value: 0 },
  'b1c3 g8f6': { priors: { g1f3: 1 }, value: 0 },
  'g1f3 g8f6': { priors: { b1c3: 1 }, value: 0 },
  'b1c3 g8f6 g1f3': { value: 0.25 },
  'g1f3 g8f6 b1c3': { value: -0.25 },
});

/** F6: the shared FEN of the two depth-3 nodes */
export const F6_TRANSPOSED_FEN = 'rnbqkb1r/pppppppp/5n2/8/8/2N2N2/PPPPPPPP/R1BQKB1R b KQkq - 3 2';
