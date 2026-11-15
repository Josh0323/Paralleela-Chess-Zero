/**
 * G1 fixture edge sets (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.1 FIX-1, §9.3 G1)
 *
 * Copied from test/search/select.test.ts, which is not modified; FIX-1 checks that Stage 1 still selects `oracle` for each
 * `predicted` is the class the §7 rule assigns from the CPU values alone; two Stage 1 fixtures are near-ties by construction
 */

import { PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';

export type EdgeSpec = readonly [action: string, prior: number, visits: number, totalValue: number];

export interface SelectFixture {
  readonly name: string;
  readonly edges: readonly EdgeSpec[];
  readonly options: PuctOptions;
  /** The action Stage 1 selects, as asserted in test/search/select.test.ts or computed from it */
  readonly oracle: string;
  readonly predicted: 'EXACT' | 'NEAR_TIE';
}

const constant = (cPuct: number, unvisitedValue = 0): PuctOptions => ({ exploration: { kind: 'constant', cPuct }, unvisitedValue });
const TABLE1: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

const FIXTURE_1: readonly EdgeSpec[] = [['e2e4', 0.5, 2, 0.5], ['d2d4', 0.3, 1, -0.25], ['g1f3', 0.2, 0, 0]];
const FRESH: readonly EdgeSpec[] = [['a2a3', 0.1, 0, 0], ['e2e4', 0.6, 0, 0], ['d2d4', 0.3, 0, 0]];
const TIED_FOUR: readonly EdgeSpec[] = [['g1f3', 0.25, 0, 0], ['b1c3', 0.25, 0, 0], ['e2e4', 0.25, 0, 0], ['d2d4', 0.25, 0, 0]];

export const G1_FIXTURES: readonly SelectFixture[] = [
  { name: 'fixture 1, c_puct 1.5', edges: FIXTURE_1, options: constant(1.5), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 1, c_puct 4', edges: FIXTURE_1, options: constant(4), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 1, c_puct 5', edges: FIXTURE_1, options: constant(5), oracle: 'g1f3', predicted: 'EXACT' },
  { name: 'fixture 2, Table 1 dynamic coefficient', edges: FIXTURE_1, options: TABLE1, oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 2, constant equal to c_init', edges: FIXTURE_1, options: constant(1.25), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 3, first selection, c_puct 1.5', edges: FRESH, options: constant(1.5), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 3, first selection, Table 1', edges: FRESH, options: TABLE1, oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 3, first selection, unvisited −0.5', edges: FRESH, options: constant(1.5, -0.5), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 3, first selection, unvisited 0.5', edges: FRESH, options: constant(1.5, 0.5), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 4, full tie to the smaller MoveId', edges: [['g1f3', 0.5, 0, 0], ['b1c3', 0.5, 0, 0]], options: constant(1), oracle: 'b1c3', predicted: 'EXACT' },
  // Both scores are exactly 0.5 in f64 (0.25·2/1 and 0.75·2/3), so the CPU decides by prior; in f32 the division 1.5 / 3 may differ from 0.5
  {
    name: 'fixture 4, exact f64 score tie broken by prior',
    edges: [['a2a4', 0.25, 0, 0], ['b2b4', 0.75, 2, 0], ['c2c4', 0, 2, -2]],
    options: constant(1),
    oracle: 'b2b4',
    predicted: 'NEAR_TIE',
  },
  { name: 'fixture 4, four-way tie, c_puct 1', edges: TIED_FOUR, options: constant(1), oracle: 'b1c3', predicted: 'EXACT' },
  { name: 'fixture 4, four-way tie reordered, c_puct 1.5', edges: [...TIED_FOUR].reverse(), options: constant(1.5), oracle: 'b1c3', predicted: 'EXACT' },
  // W = 0.5 and 0.5 + 2^-53 round to the same f32, so the f32 scores are identical and the GPU breaks the tie by key (a2a3)
  {
    name: 'fixture 4, scores one f64 ulp apart',
    edges: [['a2a3', 0.5, 1, 0.5], ['b2b3', 0.5, 1, 0.5 + 2 ** -53]],
    options: constant(1),
    oracle: 'b2b3',
    predicted: 'NEAR_TIE',
  },
  { name: 'fixture 5, n = Σ N rather than Σ N + 1', edges: [['a2a3', 0.2, 3, 1.5], ['h2h3', 0.8, 1, -0.25]], options: constant(1), oracle: 'a2a3', predicted: 'EXACT' },
  { name: 'fixture 5, n = Σ N rather than the edge count', edges: [['a2a3', 0.2, 3, 1.5], ['h2h3', 0.8, 1, 0]], options: constant(1), oracle: 'h2h3', predicted: 'EXACT' },
  {
    name: 'fixture 15, dynamic coefficient on its overflow-safe branch (c_base = 2^-1074)',
    edges: FIXTURE_1,
    options: { exploration: { kind: 'pmcts-dynamic', cInit: 1.25, cBase: Number.MIN_VALUE }, unvisitedValue: 0 },
    oracle: 'g1f3',
    predicted: 'EXACT',
  },
  { name: 'fixture 10, zero-prior edge selected through Q', edges: [['e2e4', 1, 4, -2], ['a2a3', 0, 0, 0]], options: constant(1, 0), oracle: 'a2a3', predicted: 'EXACT' },
  { name: 'fixture 10, zero-prior edge not selected', edges: [['e2e4', 1, 4, -2], ['a2a3', 0, 0, 0]], options: constant(1, -1), oracle: 'e2e4', predicted: 'EXACT' },
  { name: 'fixture 10, zero prior at the first selection', edges: [['a2a3', 0, 0, 0], ['h2h3', 1, 0, 0]], options: constant(1), oracle: 'h2h3', predicted: 'EXACT' },
  { name: 'fixture 11, one unvisited action', edges: [['e1e2', 1, 0, 0]], options: constant(1), oracle: 'e1e2', predicted: 'EXACT' },
  { name: 'fixture 11, one visited action', edges: [['e1e2', 1, 5, -5]], options: constant(2), oracle: 'e1e2', predicted: 'EXACT' },
];

/** Stage 1 fixtures that cannot be represented on the GPU, with the bound that excludes each (§3.6) */
export const G1_EXCLUDED: readonly { readonly name: string; readonly edges: readonly EdgeSpec[]; readonly options: PuctOptions; readonly code: string }[] = [
  {
    name: 'fixture 15, N = 2^51 with c_puct 1e301',
    edges: [['a2a3', 0.5, 2 ** 51, 0], ['h2h3', 0.5, 2 ** 51, 0]],
    options: constant(1e301),
    code: 'bound-exceeded',
  },
  { name: 'fixture 15, c_puct = Number.MAX_VALUE', edges: [['e2e4', 0.5, 0, 0], ['d2d4', 0.5, 1, 0]], options: constant(Number.MAX_VALUE), code: 'table-overflow' },
];
