/**
 * Real SerialMcts trees for the GPU suite (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3 G5), built once per test process
 *
 * Fixture roots F1–F6 are grown with c_puct = 1 (as in Stage 2), budgets 1, 10, 100 and 800
 * Fifty seeded random positions are grown with the UI default (Table 1) or c_puct = 1 alternately, with the uniform or the hash
 * evaluator alternately, at budgets cycling 1, 2, 10, 100; every tenth position instead gets 800 simulations
 * Selections are then queried under three option sets that need not match the growth options, since any snapshot can be queried
 */

import { ChessState, PMCTS_V4_TABLE1_PUCT, UniformEvaluator, parseMoveId, type MoveId, type PuctOptions } from '../../src/index.js';
import { MAX_TABLE_LENGTH } from '../../src/gpu/layout.js';
import type { MctsOptions } from '../../src/mcts/index.js';
import { serializeTree, type IndexedTree } from '../../src/gpu/snapshot.js';
import { C1, F2_FEN, F3_MOVES, F4_FEN, F5_TABLE, F6_TABLE } from '../fixtures/mcts.js';
import { scriptedEvaluator } from '../helpers/mcts.js';
import { allStructuralStrings, edgeOf, expanded, hashEvaluator, randomPositions, searchTree, terminal } from '../helpers/gpu.js';

export interface NamedTree {
  readonly name: string;
  readonly tree: IndexedTree;
}

/** The three §9.3 G5 query option sets */
export const QUERY_OPTIONS: readonly (readonly [string, PuctOptions])[] = [
  ['UI default: Table 1, unvisited 0', { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 }],
  ['c_puct 1, unvisited 0', { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 }],
  ['c_puct 2.5, unvisited −1', { exploration: { kind: 'constant', cPuct: 2.5 }, unvisitedValue: -1 }],
];

const TABLE1: MctsOptions = { puct: { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 } };
const F3_ROOT = (): ChessState => F3_MOVES.reduce((state, move) => state.play(move), ChessState.initial());

const FIXTURE_ROOTS: readonly (readonly [string, () => ChessState, () => import('../../src/index.js').Evaluator])[] = [
  ['F1 initial', () => ChessState.initial(), () => new UniformEvaluator()],
  ['F2 mate and fifty-move draws', () => ChessState.fromFen(F2_FEN), () => new UniformEvaluator()],
  ['F3 threefold repetition', F3_ROOT, () => new UniformEvaluator()],
  ['F4 stalemate and mate', () => ChessState.fromFen(F4_FEN), () => new UniformEvaluator()],
  ['F5 scripted', () => ChessState.initial(), () => scriptedEvaluator(F5_TABLE)],
  ['F6 transpositions', () => ChessState.initial(), () => scriptedEvaluator(F6_TABLE)],
];

const cache = new Map<string, Promise<NamedTree[]>>();

function memo(key: string, build: () => Promise<NamedTree[]>): Promise<NamedTree[]> {
  let value = cache.get(key);
  if (value === undefined) {
    value = build();
    cache.set(key, value);
  }
  return value;
}

/** F1–F6 at the given budgets */
export function fixtureTrees(budgets: readonly number[] = [1, 10, 100, 800]): Promise<NamedTree[]> {
  return memo(`fixtures:${budgets.join(',')}`, async () => {
    const out: NamedTree[] = [];
    for (const [name, root, evaluator] of FIXTURE_ROOTS) {
      for (const budget of budgets) out.push({ name: `${name}, ${budget}`, tree: serializeTree(await searchTree(root(), evaluator(), budget, C1)) });
    }
    return out;
  });
}

/** The 50 seeded random positions of G5, or the first count of them */
export function randomTrees(count = 50): Promise<NamedTree[]> {
  return memo(`random:${count}`, async () => {
    const out: NamedTree[] = [];
    const positions = randomPositions(2026, count, 60);
    for (const [i, state] of positions.entries()) {
      const budget = i % 10 === 9 ? 800 : [1, 2, 10, 100][i % 4]!;
      const evaluator = i % 2 === 0 ? new UniformEvaluator() : hashEvaluator(i);
      const growth = i % 2 === 0 ? TABLE1 : C1;
      out.push({
        name: `random ${i} (${state.history().length} plies), ${i % 2 === 0 ? 'uniform' : 'hash'}, ${budget}`,
        tree: serializeTree(await searchTree(state, evaluator, budget, growth)),
      });
    }
    return out;
  });
}

/** One 800-node tree of the initial position with the hash evaluator, used by G6 and G9 */
export function largeTree(): Promise<NamedTree[]> {
  return memo('large', async () => [
    { name: 'initial, hash evaluator, Table 1, 800', tree: serializeTree(await searchTree(ChessState.initial(), hashEvaluator(5), 800, TABLE1)) },
  ]);
}

/** G4 schedules and synthetic visit totals, shared with G11 */
export const SCHEDULES: readonly (readonly [string, PuctOptions])[] = [
  ['constant 0.25', { exploration: { kind: 'constant', cPuct: 0.25 }, unvisitedValue: 0 }],
  ['constant 1', { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 }],
  ['constant 2.5', { exploration: { kind: 'constant', cPuct: 2.5 }, unvisitedValue: 0 }],
  ['constant 10', { exploration: { kind: 'constant', cPuct: 10 }, unvisitedValue: 0 }],
  ['Table 1 dynamic', { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 }],
  ['dynamic c_base 1', { exploration: { kind: 'pmcts-dynamic', cInit: 1.25, cBase: 1 }, unvisitedValue: 0 }],
  ['dynamic c_base 1e9', { exploration: { kind: 'pmcts-dynamic', cInit: 1.25, cBase: 1e9 }, unvisitedValue: 0 }],
];

export const VISIT_TOTALS = [0, 1, 2, 3, 15, 16, 799, MAX_TABLE_LENGTH - 1];

export function nodeWithVisits(n: number): IndexedTree {
  const a = Math.ceil(n / 2);
  const b = n - a;
  const edge = (action: string, prior: number, visits: number, q: number) =>
    visits === 0 ? edgeOf(action, prior) : { action: action as MoveId, prior, visits, totalValue: q * visits, child: terminal() };
  return serializeTree(expanded([edge('e2e4', 0.5, a, 0.3), edge('d2d4', 0.3, b, -0.1), edgeOf('g1f3', 0.2)]));
}


/** The position with the most legal moves (218), used by G7 and G11 */
export const MAX_MOVES_FEN = 'R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1';

const CANONICAL = allStructuralStrings().filter((t) => {
  try {
    parseMoveId(t);
    return true;
  } catch {
    return false;
  }
});

/** A node of width edges whose winner is at local index winner, by prior (n = 0) or by Q (one visit) */
export function wideNode(width: number, winner: number, byQ: boolean): IndexedTree {
  const moves = CANONICAL.slice(0, width);
  const other = 1 / (width + 1);
  return serializeTree(
    expanded(
      moves.map((m, i) => {
        if (byQ) {
          // Uniform priors; the winner alone has one visit with Q = 1, so it scores 1 + C·P/2 against C·P for the rest
          return i === winner ? { action: m as MoveId, prior: 1 / width, visits: 1, totalValue: 1, child: terminal() } : edgeOf(m, 1 / width);
        }
        return edgeOf(m, i === winner ? 2 * other : other);
      }),
    ),
  );
}


/**
 * Nodes whose decision flips under one specific mutant, with wide margins on both sides (G4 negative controls)
 * Each must be EXACT under the real kernel; worked values are in the comments
 */
export const SENSITIVITY: readonly { readonly name: string; readonly mutant: 'M1' | 'M5'; readonly options: PuctOptions; readonly tree: IndexedTree; readonly winner: number }[] = [
  // n = 1, c_puct 1: real S[1] = 1 gives A 0.85 + 0.2/2 = 0.95 over B 0.8; M1 reads S[2] ≈ 1.414 and gives B 1.13 over A 0.99
  {
    name: 'M1-sensitive node: n = 1, c_puct 1',
    mutant: 'M1',
    options: { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 },
    tree: serializeTree(expanded([{ action: 'e2e4' as MoveId, prior: 0.2, visits: 1, totalValue: 0.85, child: terminal() }, edgeOf('d2d4', 0.8)])),
    winner: 0,
  },
  // n = 799, dynamic c_base 1: real C ≈ 7.94 gives B 7.94·0.01·28.27 ≈ 2.24 over A 0.9 + 0.28 = 1.18;
  // M5 uses C[0] ≈ 1.94 and gives A ≈ 0.97 over B ≈ 0.55
  {
    name: 'M5-sensitive node: n = 799, dynamic c_base 1',
    mutant: 'M5',
    options: { exploration: { kind: 'pmcts-dynamic', cInit: 1.25, cBase: 1 }, unvisitedValue: 0 },
    tree: serializeTree(expanded([{ action: 'e2e4' as MoveId, prior: 0.99, visits: 799, totalValue: 0.9 * 799, child: terminal() }, edgeOf('d2d4', 0.01)])),
    winner: 1,
  },
];
