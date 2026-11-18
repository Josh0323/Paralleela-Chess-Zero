/**
 * The CPU/GPU equivalence rule of docs/MILESTONE2_GPU_SELECTION_SPEC.md §6–§7, as test code
 *
 * The oracle is Stage 1 selectPuctAction on the node's original f64 statistics, called unchanged
 * The admissible set A depends only on the oracle and the f32 inputs, so a node's predicted class is known before the GPU runs
 * Every constant below is the frozen value of §6.3; none is tuned to observations
 */

import { selectPuctAction, type PuctOptions, type PuctSelection } from '../../src/index.js';
import { EDGE, EDGE_RECORD_BYTES, NODE, NODE_KIND_EXPANDED } from '../../src/gpu/layout.js';
import { nodeActionEdges, readNodeField, type IndexedTree } from '../../src/gpu/snapshot.js';
import type { SelectionTables } from '../../src/gpu/tables.js';
import type { GpuSelectionResult } from '../../src/gpu/select.js';
import { SELECT_STATUS } from '../../src/gpu/select.wgsl.js';

/** f32 unit roundoff */
export const U = 2 ** -24;
/** Smallest normal f32 */
export const ETA = 2 ** -126;
/** §6.3, frozen before any G-test ran */
export const BOUND = Object.freeze({ qVisited: 7.06, qUnvisited: 2.01, u: 11.1, componentQVisited: 6.05, componentU: 10.08 });

export type Reason = 'SCORE_WITHIN_TAU' | 'PRIOR_F32_COLLISION' | 'SUBNORMAL_PRIOR';
export type Classification = 'EXACT' | 'NEAR_TIE' | 'FAIL';

export interface EdgeAnalysis {
  readonly local: number;
  readonly slot: number;
  readonly p64: number;
  readonly p32: number;
  readonly w32: number;
  readonly visits: number;
  readonly key: number;
  readonly child: number;
  readonly q64: number;
  readonly u64: number;
  readonly s64: number;
  /** §6.3 score bound */
  readonly tau: number;
  /** §6.3 component bounds used by G11 */
  readonly boundQ: number;
  readonly boundU: number;
}

export interface NodeAnalysis {
  readonly node: number;
  readonly edgeStart: number;
  readonly oracle: PuctSelection;
  readonly n: number;
  readonly c32: number;
  readonly s32: number;
  readonly edges: readonly EdgeAnalysis[];
  /** Local indices that may be the GPU's pick, with the reason each non-oracle member is admissible */
  readonly admissible: ReadonlyMap<number, Reason | 'ORACLE'>;
  /** EXACT when |A| = 1, NEAR_TIE otherwise; known before the GPU runs */
  readonly predicted: 'EXACT' | 'NEAR_TIE';
}

export interface Comparison {
  readonly node: number;
  readonly classification: Classification;
  readonly predicted: 'EXACT' | 'NEAR_TIE';
  readonly oracleIndex: number;
  readonly gpuIndex: number;
  /** For NEAR_TIE: why the GPU's pick (or, if it agreed, the other members of A) is admissible */
  readonly reasons: readonly Reason[];
  readonly detail: string;
}

const certain = (p32: number): boolean => p32 === 0 || p32 >= ETA;
/** Every value the device may use for this f32 prior, allowing flush-to-zero of a subnormal */
const priorValues = (p32: number): readonly number[] => (certain(p32) ? [p32] : [p32, 0]);

/**
 * Analyzes one expanded node against the oracle
 *
 * @param tables - The tables the GPU used; C32 and S32 are read at the oracle's n
 */
export function analyzeNode(tree: IndexedTree, tables: SelectionTables, node: number): NodeAnalysis {
  if (readNodeField(tree, node, NODE.kind) !== NODE_KIND_EXPANDED) throw new Error(`Node ${node} is not expanded`);
  const options: PuctOptions = tables.options;
  const edgeStart = readNodeField(tree, node, NODE.edgeStart);
  const actionEdges = nodeActionEdges(tree, node);
  const oracle = selectPuctAction(actionEdges, options);
  const n = oracle.parentVisits;
  const c32 = tables.packed[n]!;
  const s32 = tables.packed[tables.length + n]!;
  const v = options.unvisitedValue;
  const view = new DataView(tree.edgeBytes.buffer, tree.edgeBytes.byteOffset, tree.edgeBytes.byteLength);

  const edges = actionEdges.map((edge, local): EdgeAnalysis => {
    const slot = edgeStart + local;
    const { q, u, score } = oracle.scores[local]!;
    const visited = edge.stats.visits > 0;
    const absQ = Math.abs(visited ? q : v);
    const aU = 1.01 * c32 * (s32 + 2) * ETA + ETA;
    return {
      local,
      slot,
      p64: edge.stats.prior,
      p32: Math.fround(edge.stats.prior),
      w32: Math.fround(edge.stats.totalValue),
      visits: edge.stats.visits,
      key: view.getUint32(slot * EDGE_RECORD_BYTES + EDGE.moveKey, true),
      child: view.getUint32(slot * EDGE_RECORD_BYTES + EDGE.child, true),
      q64: q,
      u64: u,
      s64: score,
      tau: (visited ? BOUND.qVisited : BOUND.qUnvisited) * U * absQ + BOUND.u * U * u + (4.1 + 1.03 * c32 * (s32 + 2)) * ETA,
      boundQ: visited ? BOUND.componentQVisited * U * absQ + 2.01 * ETA : U * absQ + ETA,
      boundU: BOUND.componentU * U * u + aU,
    };
  });

  const b = oracle.index;
  const eb = edges[b]!;
  const admissible = new Map<number, Reason | 'ORACLE'>([[b, 'ORACLE']]);
  for (const ej of edges) {
    if (ej.local === b) continue;
    // D1: the f32 order of the scores is certain
    if (eb.s64 - ej.s64 > eb.tau + ej.tau) continue;
    // Structural tie: the two f32 scores are bit-identical (A1, A6)
    const sameInputs = ej.p32 === eb.p32 && ej.w32 === eb.w32 && ej.visits === eb.visits && certain(ej.p32) && certain(eb.p32);
    if (n === 0 || sameInputs) {
      // D2: the f32 tie-break certainly prefers b
      const pb = priorValues(eb.p32);
      const pj = priorValues(ej.p32);
      if (Math.min(...pb) > Math.max(...pj)) continue;
      if (certain(eb.p32) && certain(ej.p32) && eb.p32 === ej.p32 && eb.key < ej.key) continue;
    }
    const reason: Reason = !certain(ej.p32) || !certain(eb.p32)
      ? 'SUBNORMAL_PRIOR'
      : ej.p64 !== eb.p64 && ej.p32 === eb.p32
        ? 'PRIOR_F32_COLLISION'
        : 'SCORE_WITHIN_TAU';
    admissible.set(ej.local, reason);
  }
  return { node, edgeStart, oracle, n, c32, s32, edges, admissible, predicted: admissible.size === 1 ? 'EXACT' : 'NEAR_TIE' };
}

/** Compares one GPU result for an expanded node with its analysis (§7.1–§7.3) */
export function compareResult(analysis: NodeAnalysis, gpu: GpuSelectionResult): Comparison {
  const base = { node: analysis.node, predicted: analysis.predicted, oracleIndex: analysis.oracle.index, gpuIndex: gpu.localIndex };
  const fail = (detail: string): Comparison => ({ ...base, classification: 'FAIL', reasons: [], detail });
  if (gpu.status !== SELECT_STATUS.OK) return fail(`status ${gpu.status}, expected OK`);
  if (gpu.parentVisits !== analysis.n) return fail(`parentVisits ${gpu.parentVisits}, oracle n = ${analysis.n}`);
  const edge = analysis.edges[gpu.localIndex];
  if (edge === undefined) return fail(`localIndex ${gpu.localIndex} outside ${analysis.edges.length} edges`);
  if (gpu.edgeSlot !== analysis.edgeStart + gpu.localIndex) return fail(`edgeSlot ${gpu.edgeSlot} ≠ edgeStart + localIndex`);
  if (gpu.child !== edge.child) return fail(`child ${gpu.child} ≠ ${edge.child}`);
  if (gpu.moveKey !== edge.key) return fail(`moveKey ${gpu.moveKey} ≠ ${edge.key}`);
  if (!analysis.admissible.has(gpu.localIndex)) {
    return fail(`GPU picked ${gpu.localIndex}, outside A = {${[...analysis.admissible.keys()].join(', ')}}; oracle ${analysis.oracle.index}`);
  }
  if (analysis.admissible.size === 1) return { ...base, classification: 'EXACT', reasons: [], detail: '' };
  const reasons = [...analysis.admissible.values()].filter((r): r is Reason => r !== 'ORACLE');
  const g = analysis.edges[gpu.localIndex]!;
  const b = analysis.edges[analysis.oracle.index]!;
  return {
    ...base,
    classification: 'NEAR_TIE',
    reasons: gpu.localIndex === analysis.oracle.index ? reasons : [analysis.admissible.get(gpu.localIndex) as Reason],
    detail: `gap ${b.s64 - g.s64}, margin ${b.tau + g.tau}`,
  };
}

/** Self-consistency (§7.4): the GPU's pick is the strict-order argmax of its own f32 score, prior and key, for some flush model */
export function selfConsistent(analysis: NodeAnalysis, diag: Float32Array, offset: number, gpuIndex: number): boolean {
  return [false, true].some((flush) => {
    let best = -1;
    let bs = 0;
    let bp = 0;
    let bk = 0;
    analysis.edges.forEach((e, i) => {
      const s = diag[offset + 3 * i + 2]!;
      const p = flush && !certain(e.p32) ? 0 : e.p32;
      if (best < 0 || s > bs || (s === bs && (p > bp || (p === bp && e.key < bk)))) {
        best = i;
        bs = s;
        bp = p;
        bk = e.key;
      }
    });
    return best === gpuIndex;
  });
}

/** Ratios |x32 − x64| / bound for q, u and score of every edge (G11) */
export function errorRatios(analysis: NodeAnalysis, diag: Float32Array, offset: number): { q: number; u: number; score: number }[] {
  return analysis.edges.map((e, i) => ({
    q: Math.abs(diag[offset + 3 * i]! - (e.visits > 0 ? e.q64 : e.q64)) / e.boundQ,
    u: Math.abs(diag[offset + 3 * i + 1]! - e.u64) / e.boundU,
    score: Math.abs(diag[offset + 3 * i + 2]! - e.s64) / e.tau,
  }));
}

/** Running totals of classifications and error ratios for one test file */
export class EquivalenceStats {
  readonly counts = { EXACT: 0, NEAR_TIE: 0, FAIL: 0, NEAR_TIE_AGREE: 0, NEAR_TIE_DIFFER: 0 };
  readonly reasons: Record<Reason, number> = { SCORE_WITHIN_TAU: 0, PRIOR_F32_COLLISION: 0, SUBNORMAL_PRIOR: 0 };
  readonly maxRatio = { q: 0, u: 0, score: 0 };
  readonly failures: Comparison[] = [];
  readonly nearTies: Comparison[] = [];
  selfConsistencyChecks = 0;
  edgesMeasured = 0;

  add(c: Comparison): void {
    this.counts[c.classification]++;
    if (c.classification === 'FAIL') this.failures.push(c);
    if (c.classification === 'NEAR_TIE') {
      this.counts[c.oracleIndex === c.gpuIndex ? 'NEAR_TIE_AGREE' : 'NEAR_TIE_DIFFER']++;
      for (const r of c.reasons) this.reasons[r]++;
      if (this.nearTies.length < 50) this.nearTies.push(c);
    }
  }

  addRatios(ratios: readonly { q: number; u: number; score: number }[]): void {
    for (const r of ratios) {
      this.maxRatio.q = Math.max(this.maxRatio.q, r.q);
      this.maxRatio.u = Math.max(this.maxRatio.u, r.u);
      this.maxRatio.score = Math.max(this.maxRatio.score, r.score);
    }
    this.edgesMeasured += ratios.length;
  }

  /** Folds another accumulator into this one */
  merge(other: EquivalenceStats): void {
    for (const k of Object.keys(this.counts) as (keyof typeof this.counts)[]) this.counts[k] += other.counts[k];
    for (const k of Object.keys(this.reasons) as Reason[]) this.reasons[k] += other.reasons[k];
    for (const k of ['q', 'u', 'score'] as const) this.maxRatio[k] = Math.max(this.maxRatio[k], other.maxRatio[k]);
    this.failures.push(...other.failures);
    for (const t of other.nearTies) if (this.nearTies.length < 50) this.nearTies.push(t);
    this.selfConsistencyChecks += other.selfConsistencyChecks;
    this.edgesMeasured += other.edgesMeasured;
  }

  get total(): number {
    return this.counts.EXACT + this.counts.NEAR_TIE + this.counts.FAIL;
  }

  toJSON(): object {
    const total = this.total;
    return {
      total,
      counts: this.counts,
      nearTieProportion: total === 0 ? 0 : this.counts.NEAR_TIE / total,
      reasons: this.reasons,
      maxRatio: this.maxRatio,
      edgesMeasured: this.edgesMeasured,
      selfConsistencyChecks: this.selfConsistencyChecks,
      failures: this.failures.slice(0, 20),
      nearTieExamples: this.nearTies.slice(0, 10),
    };
  }
}
