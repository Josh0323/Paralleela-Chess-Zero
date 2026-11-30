/**
 * Mutant descent kernels D1–D8 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.3)
 *
 * Each is a single string substitution applied to DESCEND_WGSL in test code only; the production source is never modified.
 * Each mutant must apply exactly once (DSC-1) and must produce at least one FAIL in its target test.
 */

import { DESCEND_WGSL } from '../../src/gpu/descend.wgsl.js';

export const DESCENT_MUTANTS = Object.freeze({
  /** Virtual loss ignored in the score */
  D1: ['let k = vl[slot];', 'let k = 0u;'],
  /** n′ excludes virtual loss */
  D2: ['sv += edges[slot].visits + vl[slot];', 'sv += edges[slot].visits;'],
  /** Unvisited test on N instead of N′ */
  D3: ['if (nv == 0u) { q = params.unvisitedValue; }', 'if (e.visits == 0u) { q = params.unvisitedValue; }'],
  /** Virtual loss added to the leaf edge only */
  D4: ['for (var p = c.start; p <= c.cursor; p++)', 'for (var p = c.cursor; p <= c.cursor; p++)'],
  /** Collision check removed */
  D5: ['if (vl[slot] > 0u) { stop(&c, 1u, c.start, len); }', 'if (false) { stop(&c, 1u, c.start, len); }'],
  /** Descent continues past a terminal child */
  D6: ['else if (nodes[child].kind == 1u) {', 'else if (false) {'],
  /** Child index off by one */
  D7: ['c.node = child;', 'c.node = child + 1u;'],
  /** Virtual loss decremented instead of incremented */
  D8: ['vl[sl] = vl[sl] + 1u;', 'vl[sl] = vl[sl] - 1u;'],
  /** Revision 1: ambiguity never reported */
  A1: ['else if (ambiguous) { stop(&c, 3u, c.start, c.cursor - c.start); }', 'else if (false) { stop(&c, 3u, c.start, c.cursor - c.start); }'],
  /** Revision 1: the forced prefix is ignored (the kernel selects instead) */
  A2: ['else if (ctl.cursor < params.prefixLength) {', 'else if (false) {'],
  /** Revision 1: the ambiguity test inverted, flagging separated edges instead of close ones */
  A3: ['if (sg - rj.sc <= tg + ambiguityBound(ej, kj, rj, C, S)) { amb = 1u; }', 'if (sg - rj.sc > tg + ambiguityBound(ej, kj, rj, C, S)) { amb = 1u; }'],
  /** Revision 1: T̂ = 0, so only exact f32 ties are flagged */
  A4: ['return x * TAU_REL + (TAU_ABS + (C * (S + 2.0)) * TAU_ABS_CS);', 'return 0.0 * x;'],
} as const);

export type DescentMutant = keyof typeof DESCENT_MUTANTS;

/** The mutated kernel source; throws unless the substitution applies exactly once */
export function mutantSource(name: DescentMutant): string {
  const [from, to] = DESCENT_MUTANTS[name];
  const count = DESCEND_WGSL.split(from).length - 1;
  if (count !== 1) throw new Error(`Mutant ${name} must apply exactly once, found ${count} occurrences`);
  return DESCEND_WGSL.replace(from, to);
}
