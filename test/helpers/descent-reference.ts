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
import { AMBIGUITY_BOUND, DESCEND_STATUS, WALK_KIND } from '../../src/gpu/descend.wgsl.js';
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
  /** Revision 1: the forced prefix the round was dispatched with (§17.3) */
  readonly prefix?: Uint32Array;
}

/** §17.2 T̂ of one edge, each f32 operation emulated in the kernel's order, from the GPU's own q32 and u32 */
export function gpuAmbiguityBound(e: { q32: number; u32: number; k: number; w32: number; visits: number }, c32: number, s32: number): number {
  const f = Math.fround;
  let x = f(Math.abs(e.q32) + e.u32);
  if (e.k > 0) x = f(x + f(Math.abs(e.w32) / f(e.visits + e.k)));
  return f(f(x * AMBIGUITY_BOUND.rel) + f(AMBIGUITY_BOUND.abs + f(f(c32 * f(s32 + 2)) * AMBIGUITY_BOUND.absCS)));
}

/** The §17.2 Claim's margin: T̂ must be at least this multiple of τ′ */
export const AMBIGUITY_MARGIN = 1.43;

export interface RoundCheck {
  readonly failures: readonly string[];
  readonly steps: readonly StepComparison[];
  /** Every step of every walk the host accepts took the oracle's edge (§8.3, as clarified in §16.4 of the spec) */
  readonly strict: boolean;
  /** Every step of every walk, including walks the host discards after a new terminal leaf, took the oracle's edge */
  readonly strictAll: boolean;
  /** Steps of discarded walks where the GPU took an admissible edge other than the oracle's */
  readonly divergentDiscardedSteps: number;
  /** Records the host keeps; later records follow a walk whose new leaf is terminal and are discarded */
  readonly acceptedRecords: number;
  /** Index of the first LEAF record whose new state is terminal (the host truncates there), or null */
  readonly newTerminalRecord: number | null;
  /** The virtual-loss map the kernel must have left: the input plus one per edge of every LEAF walk */
  readonly expectedVirtual: ReadonlyMap<TreeEdge, number>;
  readonly maxRatio: { q: number; u: number; score: number };
  readonly diagnosedEdges: number;
  /** Revision 1: the round stopped AMBIGUOUS */
  readonly ambiguous: boolean;
  /** Steps taken from the forced prefix */
  readonly forcedSteps: number;
  /** Smallest T̂ / τ′ over every diagnosed edge at a step with n′ ≥ 1 (EQ-3 on hardware); Infinity without diagnostics */
  readonly minBoundRatio: number;
}

export function checkRound(input: RoundCheckInput): RoundCheck {
  const { root, options, tables, mirror, round } = input;
  const prefix = input.prefix ?? new Uint32Array(0);
  let forcedSteps = 0;
  let minBoundRatio = Infinity;
  const failures: string[] = [];
  const steps: StepComparison[] = [];
  const virtual = new Map(input.virtual);
  const maxRatio = { q: 0, u: 0, score: 0 };
  let diagnosedEdges = 0;
  const walks: { start: number; length: number; kind: 'LEAF' | 'TERMINAL_CHILD' | 'COLLISION' | 'AMBIGUOUS'; leafSlot: number | null }[] = round.records.map((r) => ({
    start: r.pathStart,
    length: r.pathLength,
    kind: r.kind === WALK_KIND.LEAF ? 'LEAF' : r.kind === WALK_KIND.TERMINAL_CHILD ? 'TERMINAL_CHILD' : (failures.push(`record kind ${r.kind}`), 'LEAF'),
    leafSlot: r.leafSlot,
  }));
  const code = round.status.code;
  if (code === DESCEND_STATUS.COLLISION) walks.push({ start: round.status.failNode, length: round.status.failDetail, kind: 'COLLISION', leafSlot: null });
  else if (code === DESCEND_STATUS.AMBIGUOUS) walks.push({ start: round.status.failNode, length: round.status.failDetail, kind: 'AMBIGUOUS', leafSlot: null });
  else if (code !== DESCEND_STATUS.FULL && code !== DESCEND_STATUS.TERMINAL_CHILD) failures.push(`kernel status ${code} (${JSON.stringify(round.status)})`);
  if (code === DESCEND_STATUS.AMBIGUOUS && round.records.length === 0 && round.status.failDetail < prefix.length) failures.push('AMBIGUOUS inside the forced prefix');

  let expectedStart = 0;
  // The host keeps records up to and including the first TERMINAL_CHILD record or the first LEAF whose new state is terminal
  let acceptedRecords = round.records.length;
  let newTerminalRecord: number | null = null;
  const stepWalk: number[] = [];
  walk: for (const [w, item] of walks.entries()) {
    if (item.start !== expectedStart) failures.push(`walk ${w} starts at path position ${item.start}, expected ${expectedStart}`);
    if ((item.length < 1 && item.kind !== 'AMBIGUOUS') || item.start + item.length > round.pathCapacity) {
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
      stepWalk.push(w);
      const forced = pos < prefix.length;
      if (forced) {
        forcedSteps++;
        if (w !== 0 || slot !== prefix[pos]) failures.push(`walk ${w} step ${t}: slot ${slot} does not follow the forced prefix slot ${prefix[pos]}`);
      }
      if (cmp.classification === 'FAIL') {
        failures.push(`walk ${w} step ${t} (node ${index}): ${cmp.detail}`);
        break walk;
      }
      // Revision 1, Lemma A: every step the kernel took without flagging ambiguity is the oracle's pick; forced steps are the host's oracle picks
      if (!cmp.agrees) failures.push(`walk ${w} step ${t} (node ${index}, ${forced ? 'forced' : 'unflagged'}): GPU took ${cmp.gpuIndex}, oracle ${cmp.oracleIndex} (${cmp.detail}) — Lemma A violated`);
      if (round.diagnostics !== null) {
        const ratios = stepErrorRatios(analysis, round.diagnostics, pos * round.diagStride * 3);
        for (const r of ratios) {
          maxRatio.q = Math.max(maxRatio.q, r.q);
          maxRatio.u = Math.max(maxRatio.u, r.u);
          maxRatio.score = Math.max(maxRatio.score, r.score);
        }
        diagnosedEdges += ratios.length;
        if (analysis.n > 0) {
          analysis.edges.forEach((e, i) => {
            const at = pos * round.diagStride * 3 + 3 * i;
            const t = gpuAmbiguityBound({ q32: round.diagnostics![at]!, u32: round.diagnostics![at + 1]!, k: e.k, w32: e.w32, visits: e.visits }, analysis.c32, analysis.s32);
            minBoundRatio = Math.min(minBoundRatio, t / e.tau);
          });
        }
      }
      const edge = node.edges[local]!;
      path.push(edge);
      // The steps before an ambiguous stop all continue into an expanded child, where the ambiguous node is
      const last = t === item.length - 1 && item.kind !== 'AMBIGUOUS';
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
    if (item.kind === 'LEAF' && w < acceptedRecords && path.length === item.length) {
      const parent = path.length === 1 ? root : (path.at(-2)!.child as ExpandedNode);
      if (parent.state.play(path.at(-1)!.action).isTerminal()) {
        acceptedRecords = Math.min(acceptedRecords, w + 1);
        newTerminalRecord ??= w;
      }
    }
    expectedStart = item.start + item.length;
  }

  const records = round.records;
  if (code === DESCEND_STATUS.FULL && (records.length !== round.want || records.some((r) => r.kind !== WALK_KIND.LEAF))) failures.push(`FULL with ${records.length} records of ${round.want}`);
  if (code === DESCEND_STATUS.TERMINAL_CHILD && records.at(-1)?.kind !== WALK_KIND.TERMINAL_CHILD) failures.push('TERMINAL_CHILD status without a terminal record last');
  if (records.slice(0, -1).some((r) => r.kind !== WALK_KIND.LEAF)) failures.push('a TERMINAL_CHILD record is not the last record');
  if (code === DESCEND_STATUS.COLLISION && records.length >= round.want) failures.push('COLLISION after want records');
  for (const r of [maxRatio.q, maxRatio.u, maxRatio.score]) if (r > 1) failures.push(`error ratio ${r} exceeds 1`);
  if (minBoundRatio < AMBIGUITY_MARGIN) failures.push(`T̂ / τ′ = ${minBoundRatio} is below the §17.2 margin ${AMBIGUITY_MARGIN}`);
  if (code === DESCEND_STATUS.AMBIGUOUS && records.length >= round.want) failures.push('AMBIGUOUS after want records');
  // A collision walk counts as accepted only when no record was discarded, as in the host
  const keptWalks = acceptedRecords < round.records.length ? acceptedRecords : walks.length;
  const kept = steps.filter((_, i) => stepWalk[i]! < keptWalks);
  const dropped = steps.filter((_, i) => stepWalk[i]! >= keptWalks);
  return {
    failures,
    steps,
    strict: kept.every((s) => s.agrees),
    strictAll: steps.every((s) => s.agrees),
    divergentDiscardedSteps: dropped.filter((s) => !s.agrees).length,
    acceptedRecords,
    newTerminalRecord,
    expectedVirtual: virtual,
    maxRatio,
    diagnosedEdges,
    ambiguous: code === DESCEND_STATUS.AMBIGUOUS,
    forcedSteps,
    minBoundRatio,
  };
}

/** Running totals over many rounds */
export class DescentStats {
  readonly counts = { steps: 0, EXACT: 0, NEAR_TIE: 0, NEAR_TIE_AGREE: 0, NEAR_TIE_DIFFER: 0, FAIL: 0, rounds: 0, walks: 0 };
  readonly maxRatio = { q: 0, u: 0, score: 0 };
  diagnosedEdges = 0;
  ambiguousStops = 0;
  forcedSteps = 0;
  minBoundRatio = Infinity;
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
    if (check.ambiguous) this.ambiguousStops++;
    this.forcedSteps += check.forcedSteps;
    this.minBoundRatio = Math.min(this.minBoundRatio, check.minBoundRatio);
    for (const f of check.failures) if (this.failures.length < 50) this.failures.push(`${label}: ${f}`);
  }

  summary(): Record<string, unknown> {
    return { ...this.counts, maxRatio: { ...this.maxRatio }, diagnosedEdges: this.diagnosedEdges, ambiguousStops: this.ambiguousStops, forcedSteps: this.forcedSteps, minBoundRatio: Number.isFinite(this.minBoundRatio) ? this.minBoundRatio : null, failures: this.failures.length, divergent: [...this.divergent] };
  }
}

// ---- REF-1: the §5.3 round protocol on the CPU, with oracle picks in place of the GPU ----

export interface ReferenceWalk {
  readonly nodes: readonly ExpandedNode[];
  readonly edges: readonly TreeEdge[];
}

export type ReferenceStop = 'FULL' | 'COLLISION' | 'TERMINAL_CHILD' | 'AMBIGUOUS';

export interface ReferenceRound {
  readonly records: readonly (ReferenceWalk & { readonly kind: 'LEAF' | 'TERMINAL_CHILD' })[];
  readonly stop: ReferenceStop;
  /** The walk that collided (COLLISION), or the partial walk before the ambiguous node (AMBIGUOUS) */
  readonly collision: ReferenceWalk | null;
}

/** Decides, for REF-2, whether a non-forced step is declared ambiguous: (walk index in the round, node, depth) */
export type AmbiguityInjector = (walk: number, node: ExpandedNode, depth: number) => boolean;

/** BatchedMcts.#walk: descend with the batch's virtual losses added, to an unexpanded edge or a terminal child */
export function referenceWalk(root: ExpandedNode, virtual: ReadonlyMap<TreeEdge, number>, options: PuctOptions): ReferenceWalk {
  return referenceWalkFrom(root, virtual, options, [], null).walk;
}

/** referenceWalk following a forced prefix first, and stopping where inject declares a non-forced step ambiguous */
export function referenceWalkFrom(
  root: ExpandedNode,
  virtual: ReadonlyMap<TreeEdge, number>,
  options: PuctOptions,
  forced: readonly TreeEdge[],
  inject: ((node: ExpandedNode, depth: number) => boolean) | null,
): { walk: ReferenceWalk; ambiguous: boolean } {
  const nodes: ExpandedNode[] = [];
  const edges: TreeEdge[] = [];
  let node = root;
  for (;;) {
    const depth = edges.length;
    if (depth < forced.length) {
      const edge = forced[depth]!;
      if (!node.edges.includes(edge)) throw new Error('A forced prefix edge is not an edge of its node');
      nodes.push(node);
      edges.push(edge);
      if (edge.child === null || edge.child.kind === 'terminal') return { walk: { nodes, edges }, ambiguous: false };
      node = edge.child;
      continue;
    }
    if (inject !== null && inject(node, depth)) return { walk: { nodes, edges }, ambiguous: true };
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
    if (edge.child === null || edge.child.kind === 'terminal') return { walk: { nodes, edges }, ambiguous: false };
    node = edge.child;
  }
}

/** One round with the kernel's semantics (§5.2): LEAF walks add virtual loss to a local copy; stop on want, collision or terminal child */
export function referenceRound(
  root: ExpandedNode,
  virtual: ReadonlyMap<TreeEdge, number>,
  want: number,
  options: PuctOptions,
  forced: readonly TreeEdge[] = [],
  inject: AmbiguityInjector | null = null,
): ReferenceRound {
  const local = new Map(virtual);
  const records: (ReferenceWalk & { kind: 'LEAF' | 'TERMINAL_CHILD' })[] = [];
  for (;;) {
    const w = records.length;
    const { walk, ambiguous } = referenceWalkFrom(root, local, options, w === 0 ? forced : [], inject === null ? null : (node, depth) => inject(w, node, depth));
    if (ambiguous) return { records, stop: 'AMBIGUOUS', collision: walk };
    const leaf = walk.edges.at(-1)!;
    if (leaf.child !== null) {
      records.push({ ...walk, kind: 'TERMINAL_CHILD' });
      return { records, stop: 'TERMINAL_CHILD', collision: null };
    }
    if (local.has(leaf)) return { records, stop: 'COLLISION', collision: walk };
    records.push({ ...walk, kind: 'LEAF' });
    for (const edge of walk.edges) local.set(edge, (local.get(edge) ?? 0) + 1);
    if (records.length === want) return { records, stop: 'FULL', collision: null };
  }
}

/**
 * A GpuBatchedMcts roundSource that serves the reference round as the kernel would encode it (paths of edge slots, walk records,
 * status), so REF-1 drives the production host loop with oracle picks in place of the GPU
 */
export async function referenceRoundSource(
  info: {
    readonly root: ExpandedNode;
    readonly virtual: ReadonlyMap<TreeEdge, number>;
    readonly want: number;
    readonly pathCapacity: number;
    readonly options: PuctOptions;
    readonly mirror: TreeMirror;
    readonly prefix?: Uint32Array;
  },
  inject: AmbiguityInjector | null = null,
): Promise<DescentRound> {
  const forced = [...(info.prefix ?? [])].map((slot) => info.mirror.edge(slot)!);
  const reference = referenceRound(info.root, info.virtual, info.want, info.options, forced, inject);
  const paths = new Uint32Array(info.pathCapacity);
  let cursor = 0;
  const place = (walk: ReferenceWalk) => {
    const start = cursor;
    for (const edge of walk.edges) paths[cursor++] = info.mirror.edgeSlot(edge)!;
    return { start, length: walk.edges.length, leafSlot: info.mirror.edgeSlot(walk.edges.at(-1)!)! };
  };
  const records = reference.records.map((r) => {
    const p = place(r);
    return Object.freeze({ pathStart: p.start, pathLength: p.length, leafSlot: p.leafSlot, kind: r.kind === 'LEAF' ? WALK_KIND.LEAF : WALK_KIND.TERMINAL_CHILD });
  });
  let failNode = 0xffffffff;
  let failDetail = 0;
  if (reference.collision !== null) {
    const p = place(reference.collision);
    failNode = p.start;
    failDetail = p.length;
  }
  const code = { FULL: DESCEND_STATUS.FULL, COLLISION: DESCEND_STATUS.COLLISION, TERMINAL_CHILD: DESCEND_STATUS.TERMINAL_CHILD, AMBIGUOUS: DESCEND_STATUS.AMBIGUOUS }[reference.stop];
  return Object.freeze({
    want: info.want,
    status: Object.freeze({ code, walksProduced: records.length, failNode, failDetail }),
    records: Object.freeze(records),
    paths,
    pathCapacity: info.pathCapacity,
    diagnostics: null,
    diagStride: 0,
  });
}

// ---- EQ-3: the kernel's selection and §17.2 ambiguity test, emulated in f32 for one step ----

export interface EmulatedStep {
  readonly pick: number;
  readonly ambiguous: boolean;
  readonly n: number;
  /** Per edge: f32 q, u, score and T̂ */
  readonly edges: readonly { q32: number; u32: number; s32: number; bound: number }[];
}

/** Node flags exactly as the arena computes them (M2 §3.1) */
export function priorFlags(priors: readonly number[]): number {
  let flags = 0;
  const seen = new Map<number, number>();
  for (const p of priors) {
    const p32 = Math.fround(p);
    if (p > 0 && p32 < 2 ** -126) flags |= 1;
    const earlier = seen.get(p32);
    if (earlier === undefined) seen.set(p32, p);
    else if (earlier !== p) flags |= 2;
  }
  return flags;
}

export function emulateKernelStep(edges: readonly TreeEdge[], virtual: ReadonlyMap<TreeEdge, number>, options: PuctOptions, tables: SelectionTables): EmulatedStep {
  const f = Math.fround;
  const flags = priorFlags(edges.map((e) => e.stats.prior));
  const n = edges.reduce((s, e) => s + e.stats.visits + (virtual.get(e) ?? 0), 0);
  if (n >= tables.length) throw new Error('n′ outside the tables');
  const C = tables.packed[n]!;
  const S = tables.packed[tables.length + n]!;
  const v = f(options.unvisitedValue);
  const scored = edges.map((e) => {
    const k = virtual.get(e) ?? 0;
    const P = f(e.stats.prior);
    const W = f(e.stats.totalValue);
    const N = e.stats.visits;
    const nf = f(N + k);
    const q32 = N + k === 0 ? v : k === 0 ? f(W / nf) : f(f(W - f(k)) / nf);
    const u32 = f(C * f(f(P * S) / f(1 + nf)));
    const s32 = f(q32 + u32);
    return { q32, u32, s32, bound: gpuAmbiguityBound({ q32, u32, k, w32: W, visits: N }, C, S), P, k, N, key: encodeMoveKey(e.action) };
  });
  let pick = 0;
  scored.forEach((x, i) => {
    const b = scored[pick]!;
    if (i !== pick && (x.s32 > b.s32 || (x.s32 === b.s32 && (x.P > b.P || (x.P === b.P && x.key < b.key))))) pick = i;
  });
  const g = scored[pick]!;
  let ambiguous = false;
  if (n === 0) ambiguous = flags !== 0;
  else {
    scored.forEach((j, i) => {
      if (i === pick) return;
      if (j.N === 0 && g.N === 0 && j.k === 0 && g.k === 0 && j.P === g.P && flags === 0) return;
      if (f(g.s32 - j.s32) <= f(g.bound + j.bound)) ambiguous = true;
    });
  }
  return { pick, ambiguous, n, edges: scored.map(({ q32, u32, s32, bound }) => ({ q32, u32, s32, bound })) };
}
