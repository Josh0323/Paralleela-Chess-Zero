/**
 * Lean CPU selection baseline for the P5 benchmark (docs/MILESTONE2_GPU_SELECTION_SPEC.md §10, §15)
 *
 * It does, in f64 on the CPU, the per-request work the GPU kernel does, and nothing else:
 * - the exact integer visit sum n;
 * - for each edge, q = (N == 0 ? unvisitedValue : W / N) and u = C[n] · ((P · S[n]) / (1 + N)), grouped exactly as Stage 1;
 * - the argmax under Stage 1's strict order: larger score, then larger prior, then smaller move key
 *
 * Everything the kernel does not do per request is hoisted into buildLeanTree, outside any timing:
 * - option and edge validation: the snapshot already passed Stage 1's validators when it was serialized (§3.6);
 * - C[n] = explorationCoefficient(schedule, n) and S[n] = Math.sqrt(n), computed with the Stage 1 functions, as the GPU's tables are;
 * - flat typed arrays of the snapshot's original f64 statistics, so nothing is allocated per request
 *
 * Because the operations and their grouping are Stage 1's, the scores are bit-identical to selectPuctAction's,
 * and the move key order equals compareMoveIds order (§3.4), so the pick equals selectPuctAction(...).index on every node
 * test/gpu-cpu/lean-select.test.ts checks that, and the benchmark rechecks it for every timed request
 *
 * Test and benchmark code only: production CPU PUCT (src/search) is unchanged and does not use this
 */

import type { PuctOptions } from '../../src/index.js';
import { EDGE, EDGE_RECORD_BYTES, NODE } from '../../src/gpu/layout.js';
import { readNodeField, type IndexedTree } from '../../src/gpu/snapshot.js';
import { explorationCoefficient } from '../../src/search/exploration.js';

export interface LeanTree {
  readonly edgeStart: Uint32Array;
  readonly edgeCount: Uint32Array;
  readonly prior: Float64Array;
  readonly totalValue: Float64Array;
  readonly visits: Uint32Array;
  readonly key: Uint32Array;
  /** explorationCoefficient(schedule, n) for n < length */
  readonly c: Float64Array;
  /** Math.sqrt(n) for n < length */
  readonly s: Float64Array;
  readonly unvisitedValue: number;
}

/** Flattens a snapshot's f64 side tables and precomputes the f64 coefficient and square-root tables for n < length */
export function buildLeanTree(tree: IndexedTree, options: PuctOptions, length: number = tree.maxVisitSum + 1): LeanTree {
  if (length < tree.maxVisitSum + 1) throw new Error(`Lean tables need length ≥ ${tree.maxVisitSum + 1}`);
  const edgeStart = new Uint32Array(tree.nodeCount);
  const edgeCount = new Uint32Array(tree.nodeCount);
  for (let i = 0; i < tree.nodeCount; i++) {
    edgeStart[i] = readNodeField(tree, i, NODE.edgeStart);
    edgeCount[i] = readNodeField(tree, i, NODE.edgeCount);
  }
  const view = new DataView(tree.edgeBytes.buffer, tree.edgeBytes.byteOffset, tree.edgeBytes.byteLength);
  const key = new Uint32Array(tree.edgeCount);
  for (let slot = 0; slot < tree.edgeCount; slot++) key[slot] = view.getUint32(slot * EDGE_RECORD_BYTES + EDGE.moveKey, true);
  const c = new Float64Array(length);
  const s = new Float64Array(length);
  for (let n = 0; n < length; n++) {
    c[n] = explorationCoefficient(options.exploration, n);
    s[n] = Math.sqrt(n);
  }
  return {
    edgeStart,
    edgeCount,
    prior: Float64Array.from(tree.edgePrior64),
    totalValue: Float64Array.from(tree.edgeTotalValue64),
    visits: Uint32Array.from(tree.edgeVisits),
    key,
    c,
    s,
    unvisitedValue: options.unvisitedValue,
  };
}

/** The local index of the selected edge of an expanded node; no validation, no allocation */
export function leanSelect(t: LeanTree, node: number): number {
  const start = t.edgeStart[node]!;
  const count = t.edgeCount[node]!;
  let n = 0;
  for (let i = 0; i < count; i++) n += t.visits[start + i]!;
  const coefficient = t.c[n]!;
  const sqrtParent = t.s[n]!;
  let best = -1;
  let bestScore = 0;
  let bestPrior = 0;
  let bestKey = 0;
  for (let i = 0; i < count; i++) {
    const slot = start + i;
    const visits = t.visits[slot]!;
    const prior = t.prior[slot]!;
    const q = visits === 0 ? t.unvisitedValue : t.totalValue[slot]! / visits;
    const u = coefficient * ((prior * sqrtParent) / (1 + visits));
    const score = q + u;
    const key = t.key[slot]!;
    if (best < 0 || score > bestScore || (score === bestScore && (prior > bestPrior || (prior === bestPrior && key < bestKey)))) {
      best = i;
      bestScore = score;
      bestPrior = prior;
      bestKey = key;
    }
  }
  return best;
}
