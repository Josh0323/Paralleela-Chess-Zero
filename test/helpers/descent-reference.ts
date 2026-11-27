/**
 * CPU oracle and classifier for the Phase A descent (docs/MILESTONE3_GPU_DESCENT_SPEC.md §8)
 *
 * Per step, the oracle is Stage 1 selectPuctAction on the CPU's virtual-loss-adjusted f64 statistics, which is exactly the call
 * BatchedMcts.#walk makes: applyVirtualLoss(stats, k) for an edge with k ≥ 1 virtual losses, the stats themselves otherwise.
 * The admissible set follows Milestone 2 §7.2 with τ′ (§8.2) in place of τ, and a structural tie also requires equal k.
 * Every constant is the frozen value of §8.2; none is tuned to observations.
 */

import { applyVirtualLoss, selectPuctAction, type ActionEdge, type PuctOptions, type PuctSelection } from '../../src/index.js';
import type { ExpandedNode, TreeEdge } from '../../src/mcts/node.js';
import type { TreeMirror } from '../../src/gpu/arena.js';
import type { DescentRound } from '../../src/gpu/descend.js';
import { DESCEND_STATUS, WALK_KIND } from '../../src/gpu/descend.wgsl.js';
import { encodeMoveKey } from '../../src/gpu/move-key.js';
import type { SelectionTables } from '../../src/gpu/tables.js';
import { ETA, U, type Classification, type Reason } from './equivalence.js';

/** §8.2, frozen at approval; the k = 0 values are Milestone 2's §6.3 constants */
export const BOUND_VL = Object.freeze({
  qVisited: 7.06,
  qUnvisited: 2.01,
  qW: 1.02,
  u: 11.1,
  absM2: 4.1,
  absVl: 5.2,
  componentQ: 6.05,
  componentQW: 1.01,
  componentU: 10.08,
});

export interface StepEdge {
  readonly local: number;
  readonly action: string;
  readonly key: number;
  /** Virtual-loss count k of the edge during this step */
  readonly k: number;
  /** Unadjusted CPU statistics */
  readonly prior: number;
  readonly visits: number;
  readonly totalValue: number;
  readonly p32: number;
  readonly w32: number;
  /** Oracle values on the adjusted statistics */
  readonly q64: number;
  readonly u64: number;
  readonly s64: number;
  readonly tau: number;
  readonly boundQ: number;
  readonly boundU: number;
}

export interface StepAnalysis {
  readonly oracle: PuctSelection;
  /** n′ = Σ (N + k) */
  readonly n: number;
  readonly c32: number;
  readonly s32: number;
  readonly edges: readonly StepEdge[];
  readonly admissible: ReadonlyMap<number, Reason | 'ORACLE'>;
  readonly predicted: 'EXACT' | 'NEAR_TIE';
}

const certain = (p32: number): boolean => p32 === 0 || p32 >= ETA;
const priorValues = (p32: number): readonly number[] => (certain(p32) ? [p32] : [p32, 0]);

/** The τ′ score bound and the component bounds of one edge (§8.2) */
export function edgeBounds(e: { k: number; visits: number; totalValue: number; q64: number; u64: number }, unvisitedValue: number, c32: number, s32: number): { tau: number; boundQ: number; boundU: number } {
  const cs = c32 * (s32 + 2);
  const boundU = BOUND_VL.componentU * U * e.u64 + 1.01 * cs * ETA + ETA;
  if (e.k === 0) {
    const visited = e.visits > 0;
    const absQ = Math.abs(visited ? e.q64 : unvisitedValue);
    return {
      tau: (visited ? BOUND_VL.qVisited : BOUND_VL.qUnvisited) * U * absQ + BOUND_VL.u * U * e.u64 + (BOUND_VL.absM2 + 1.03 * cs) * ETA,
      boundQ: visited ? BOUND_VL.componentQ * U * absQ + 2.01 * ETA : U * absQ + ETA,
      boundU,
    };
  }
  const nv = e.visits + e.k;
  const wTerm = Math.abs(e.totalValue) / nv;
  return {
    tau: BOUND_VL.qVisited * U * Math.abs(e.q64) + BOUND_VL.qW * U * wTerm + BOUND_VL.u * U * e.u64 + (BOUND_VL.absVl + 1.03 * cs) * ETA,
    boundQ: BOUND_VL.componentQ * U * Math.abs(e.q64) + BOUND_VL.componentQW * U * wTerm + 3.02 * ETA,
    boundU,
  };
}

/**
 * Analyzes one descent step: the node's edges, the batch's virtual-loss map at that moment, and the tables the GPU used
 *
 * @throws if n′ is outside the tables, which the kernel reports as TABLE_RANGE
 */
export function analyzeStep(edges: readonly TreeEdge[], virtual: ReadonlyMap<TreeEdge, number>, options: PuctOptions, tables: SelectionTables): StepAnalysis {
  const adjusted: ActionEdge[] = edges.map((edge) => {
    const k = virtual.get(edge);
    return { action: edge.action, stats: k === undefined ? edge.stats : applyVirtualLoss(edge.stats, k) };
  });
  const oracle = selectPuctAction(adjusted, options);
  const n = oracle.parentVisits;
  if (n >= tables.length) throw new Error(`n′ = ${n} is outside the tables (length ${tables.length})`);
  const c32 = tables.packed[n]!;
  const s32 = tables.packed[tables.length + n]!;
  const v = options.unvisitedValue;
  const analyzed = edges.map((edge, local): StepEdge => {
    const k = virtual.get(edge) ?? 0;
    const { q, u, score } = oracle.scores[local]!;
    const base = { k, visits: edge.stats.visits, totalValue: edge.stats.totalValue, q64: q, u64: u };
    return {
      local,
      action: edge.action,
      key: encodeMoveKey(edge.action),
      k,
      prior: edge.stats.prior,
      visits: edge.stats.visits,
      totalValue: edge.stats.totalValue,
      p32: Math.fround(edge.stats.prior),
      w32: Math.fround(edge.stats.totalValue),
      q64: q,
      u64: u,
      s64: score,
      ...edgeBounds(base, v, c32, s32),
    };
  });

  const b = oracle.index;
  const eb = analyzed[b]!;
  const admissible = new Map<number, Reason | 'ORACLE'>([[b, 'ORACLE']]);
  for (const ej of analyzed) {
    if (ej.local === b) continue;
    if (eb.s64 - ej.s64 > eb.tau + ej.tau) continue;
    const sameInputs = ej.p32 === eb.p32 && ej.w32 === eb.w32 && ej.visits === eb.visits && ej.k === eb.k && certain(ej.p32) && certain(eb.p32);
    if (n === 0 || sameInputs) {
      const pb = priorValues(eb.p32);
      const pj = priorValues(ej.p32);
      if (Math.min(...pb) > Math.max(...pj)) continue;
      if (certain(eb.p32) && certain(ej.p32) && eb.p32 === ej.p32 && eb.key < ej.key) continue;
    }
    const reason: Reason = !certain(ej.p32) || !certain(eb.p32)
      ? 'SUBNORMAL_PRIOR'
      : ej.prior !== eb.prior && ej.p32 === eb.p32
        ? 'PRIOR_F32_COLLISION'
        : 'SCORE_WITHIN_TAU';
    admissible.set(ej.local, reason);
  }
  return { oracle, n, c32, s32, edges: analyzed, admissible, predicted: admissible.size === 1 ? 'EXACT' : 'NEAR_TIE' };
}

export interface StepComparison {
  readonly classification: Classification;
  /** g = b: the GPU took the oracle's edge */
  readonly agrees: boolean;
  readonly oracleIndex: number;
  readonly gpuIndex: number;
  readonly reasons: readonly Reason[];
  readonly detail: string;
}

/** §8.3 per-step classification of the GPU's local pick */
export function classifyStep(analysis: StepAnalysis, gpuIndex: number): StepComparison {
  const base = { oracleIndex: analysis.oracle.index, gpuIndex, agrees: gpuIndex === analysis.oracle.index };
  if (!Number.isInteger(gpuIndex) || gpuIndex < 0 || gpuIndex >= analysis.edges.length) {
    return { ...base, agrees: false, classification: 'FAIL', reasons: [], detail: `GPU index ${gpuIndex} outside ${analysis.edges.length} edges` };
  }
  if (!analysis.admissible.has(gpuIndex)) {
    return { ...base, classification: 'FAIL', reasons: [], detail: `GPU picked ${gpuIndex}, outside A = {${[...analysis.admissible.keys()].join(', ')}}; oracle ${analysis.oracle.index}` };
  }
  if (analysis.admissible.size === 1) return { ...base, classification: 'EXACT', reasons: [], detail: '' };
  const reasons = [...analysis.admissible.values()].filter((r): r is Reason => r !== 'ORACLE');
  const g = analysis.edges[gpuIndex]!;
  const b = analysis.edges[analysis.oracle.index]!;
  return { ...base, classification: 'NEAR_TIE', reasons, detail: `gap ${b.s64 - g.s64}, margin ${b.tau + g.tau}` };
}

/** |x32 − x64| / bound for q, u and score of every edge of a diagnosed step */
export function stepErrorRatios(analysis: StepAnalysis, diag: Float32Array, offset: number): { q: number; u: number; score: number }[] {
  return analysis.edges.map((e, i) => ({
    q: Math.abs(diag[offset + 3 * i]! - e.q64) / e.boundQ,
    u: Math.abs(diag[offset + 3 * i + 1]! - e.u64) / e.boundU,
    score: Math.abs(diag[offset + 3 * i + 2]! - e.s64) / e.tau,
  }));
}

// ---- Round checker (§8.3): replays one GPU round against the oracle, following the GPU's admissible choices ----

export interface RoundCheckInput {
  readonly root: ExpandedNode;
  /** The CPU virtual-loss map when the round was dispatched */
  readonly virtual: ReadonlyMap<TreeEdge, number>;
  readonly options: PuctOptions;
  readonly tables: SelectionTables;
  readonly mirror: TreeMirror;
  readonly round: DescentRound;
}

export interface RoundCheck {
  readonly failures: readonly string[];
  readonly steps: readonly StepComparison[];
  /** Every step took the oracle's edge */
  readonly strict: boolean;
  /** The virtual-loss map the kernel must have left: the input plus one per edge of every LEAF walk */
  readonly expectedVirtual: ReadonlyMap<TreeEdge, number>;
  readonly maxRatio: { q: number; u: number; score: number };
  readonly diagnosedEdges: number;
}

export function checkRound(input: RoundCheckInput): RoundCheck {
  const { root, options, tables, mirror, round } = input;
  const failures: string[] = [];
  const steps: StepComparison[] = [];
  const virtual = new Map(input.virtual);
  const maxRatio = { q: 0, u: 0, score: 0 };
  let diagnosedEdges = 0;
  const walks: { start: number; length: number; kind: 'LEAF' | 'TERMINAL_CHILD' | 'COLLISION'; leafSlot: number | null }[] = round.records.map((r) => ({
    start: r.pathStart,
    length: r.pathLength,
    kind: r.kind === WALK_KIND.LEAF ? 'LEAF' : r.kind === WALK_KIND.TERMINAL_CHILD ? 'TERMINAL_CHILD' : (failures.push(`record kind ${r.kind}`), 'LEAF'),
    leafSlot: r.leafSlot,
  }));
  const code = round.status.code;
  if (code === DESCEND_STATUS.COLLISION) walks.push({ start: round.status.failNode, length: round.status.failDetail, kind: 'COLLISION', leafSlot: null });
  else if (code !== DESCEND_STATUS.FULL && code !== DESCEND_STATUS.TERMINAL_CHILD) failures.push(`kernel status ${code} (${JSON.stringify(round.status)})`);

  let expectedStart = 0;
  walk: for (const [w, item] of walks.entries()) {
    if (item.start !== expectedStart) failures.push(`walk ${w} starts at path position ${item.start}, expected ${expectedStart}`);
    if (item.length < 1 || item.start + item.length > round.pathCapacity) {
      failures.push(`walk ${w} has length ${item.length} at ${item.start}, capacity ${round.pathCapacity}`);
      break;
    }
    let node: ExpandedNode = root;
    const path: TreeEdge[] = [];
    for (let t = 0; t < item.length; t++) {
      const pos = item.start + t;
      const slot = round.paths[pos]!;
      const index = mirror.nodeIndex(node);
      if (index === undefined) {
        failures.push(`walk ${w} step ${t}: node not in the arena`);
        break walk;
      }
      const local = slot - mirror.edgeStart(index);
      const analysis = analyzeStep(node.edges, virtual, options, tables);
      const cmp = classifyStep(analysis, local);
      steps.push(cmp);
      if (cmp.classification === 'FAIL') {
        failures.push(`walk ${w} step ${t} (node ${index}): ${cmp.detail}`);
        break walk;
      }
      if (round.diagnostics !== null) {
        const ratios = stepErrorRatios(analysis, round.diagnostics, pos * round.diagStride * 3);
        for (const r of ratios) {
          maxRatio.q = Math.max(maxRatio.q, r.q);
          maxRatio.u = Math.max(maxRatio.u, r.u);
          maxRatio.score = Math.max(maxRatio.score, r.score);
        }
        diagnosedEdges += ratios.length;
      }
      const edge = node.edges[local]!;
      path.push(edge);
      const last = t === item.length - 1;
      if (!last) {
        if (edge.child === null || edge.child.kind !== 'expanded') {
          failures.push(`walk ${w} continues past ${edge.child === null ? 'an unexpanded' : 'a terminal'} edge at step ${t}`);
          break walk;
        }
        node = edge.child;
        continue;
      }
      const expected = edge.child === null ? ((virtual.get(edge) ?? 0) > 0 ? 'COLLISION' : 'LEAF') : edge.child.kind === 'terminal' ? 'TERMINAL_CHILD' : 'CONTINUE';
      if (expected !== item.kind) failures.push(`walk ${w} ended as ${item.kind}, but its last edge means ${expected}`);
      if (item.leafSlot !== null && item.leafSlot !== slot) failures.push(`walk ${w} leafSlot ${item.leafSlot} ≠ last path slot ${slot}`);
    }
    if (item.kind === 'LEAF') for (const edge of path) virtual.set(edge, (virtual.get(edge) ?? 0) + 1);
    expectedStart = item.start + item.length;
  }

  const records = round.records;
  if (code === DESCEND_STATUS.FULL && (records.length !== round.want || records.some((r) => r.kind !== WALK_KIND.LEAF))) failures.push(`FULL with ${records.length} records of ${round.want}`);
  if (code === DESCEND_STATUS.TERMINAL_CHILD && records.at(-1)?.kind !== WALK_KIND.TERMINAL_CHILD) failures.push('TERMINAL_CHILD status without a terminal record last');
  if (records.slice(0, -1).some((r) => r.kind !== WALK_KIND.LEAF)) failures.push('a TERMINAL_CHILD record is not the last record');
  if (code === DESCEND_STATUS.COLLISION && records.length >= round.want) failures.push('COLLISION after want records');
  for (const r of [maxRatio.q, maxRatio.u, maxRatio.score]) if (r > 1) failures.push(`error ratio ${r} exceeds 1`);
  return { failures, steps, strict: steps.every((s) => s.agrees), expectedVirtual: virtual, maxRatio, diagnosedEdges };
}

/** Running totals over many rounds */
export class DescentStats {
  readonly counts = { steps: 0, EXACT: 0, NEAR_TIE: 0, NEAR_TIE_AGREE: 0, NEAR_TIE_DIFFER: 0, FAIL: 0, rounds: 0, walks: 0 };
  readonly maxRatio = { q: 0, u: 0, score: 0 };
  diagnosedEdges = 0;
  readonly failures: string[] = [];
  /** Admissible near-ties where the GPU took a different edge than the f64 oracle (ADMISSIBLE-DIVERGENT steps) */
  readonly divergent: string[] = [];

  add(check: RoundCheck, round: DescentRound, label: string): void {
    this.counts.rounds++;
    this.counts.walks += round.records.length;
    for (const s of check.steps) {
      this.counts.steps++;
      this.counts[s.classification]++;
      if (s.classification === 'NEAR_TIE') this.counts[s.agrees ? 'NEAR_TIE_AGREE' : 'NEAR_TIE_DIFFER']++;
      if (s.classification === 'NEAR_TIE' && !s.agrees && this.divergent.length < 50) {
        this.divergent.push(`${label}: oracle ${s.oracleIndex}, gpu ${s.gpuIndex}, ${s.reasons.join('+')}, ${s.detail}`);
      }
    }
    for (const k of ['q', 'u', 'score'] as const) this.maxRatio[k] = Math.max(this.maxRatio[k], check.maxRatio[k]);
    this.diagnosedEdges += check.diagnosedEdges;
    for (const f of check.failures) if (this.failures.length < 50) this.failures.push(`${label}: ${f}`);
  }

  summary(): Record<string, unknown> {
    return { ...this.counts, maxRatio: { ...this.maxRatio }, diagnosedEdges: this.diagnosedEdges, failures: this.failures.length, divergent: [...this.divergent] };
  }
}

// ---- REF-1: the §5.3 round protocol on the CPU, with oracle picks in place of the GPU ----

export interface ReferenceWalk {
  readonly nodes: readonly ExpandedNode[];
  readonly edges: readonly TreeEdge[];
}

export type ReferenceStop = 'FULL' | 'COLLISION' | 'TERMINAL_CHILD';

export interface ReferenceRound {
  readonly records: readonly (ReferenceWalk & { readonly kind: 'LEAF' | 'TERMINAL_CHILD' })[];
  readonly stop: ReferenceStop;
}

/** BatchedMcts.#walk: descend with the batch's virtual losses added, to an unexpanded edge or a terminal child */
export function referenceWalk(root: ExpandedNode, virtual: ReadonlyMap<TreeEdge, number>, options: PuctOptions): ReferenceWalk {
  const nodes: ExpandedNode[] = [];
  const edges: TreeEdge[] = [];
  let node = root;
  for (;;) {
    const selection = selectPuctAction(
      node.edges.map((edge) => {
        const losses = virtual.get(edge);
        return { action: edge.action, stats: losses === undefined ? edge.stats : applyVirtualLoss(edge.stats, losses) };
      }),
      options,
    );
    const edge = node.edges[selection.index]!;
    nodes.push(node);
    edges.push(edge);
    if (edge.child === null || edge.child.kind === 'terminal') return { nodes, edges };
    node = edge.child;
  }
}

/** One round with the kernel's semantics (§5.2): LEAF walks add virtual loss to a local copy; stop on want, collision or terminal child */
export function referenceRound(root: ExpandedNode, virtual: ReadonlyMap<TreeEdge, number>, want: number, options: PuctOptions): ReferenceRound {
  const local = new Map(virtual);
  const records: (ReferenceWalk & { kind: 'LEAF' | 'TERMINAL_CHILD' })[] = [];
  for (;;) {
    const walk = referenceWalk(root, local, options);
    const leaf = walk.edges.at(-1)!;
    if (leaf.child !== null) {
      records.push({ ...walk, kind: 'TERMINAL_CHILD' });
      return { records, stop: 'TERMINAL_CHILD' };
    }
    if (local.has(leaf)) return { records, stop: 'COLLISION' };
    records.push({ ...walk, kind: 'LEAF' });
    for (const edge of walk.edges) local.set(edge, (local.get(edge) ?? 0) + 1);
    if (records.length === want) return { records, stop: 'FULL' };
  }
}

export interface ProtocolCounters {
  rounds: number;
  terminalChildStops: number;
  newTerminalTruncations: number;
  discardedRecords: number;
  collisions: number;
  collisionsIgnoredAfterTruncation: number;
}
