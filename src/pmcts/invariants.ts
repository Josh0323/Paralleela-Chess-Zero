/**
 * Independent invariant checks for the particle search (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §8, I-B1 … I-B6)
 *
 * It re-derives everything from describe(), the flat encoding and the iteration trace with its own arithmetic, and never calls the
 * search's policy, threshold or backup code
 */

import { KIND_EXPANDED, KIND_TERMINAL, NO_CHILD, THRESHOLD_RESOLUTION } from './config.js';
import { PmctsError } from './errors.js';
import type { IterationTrace, ParticleMcts } from './particle.js';
import { NODE_WORDS } from './tree.js';

/** Float tolerance for sums of normalized weights and for v ∈ [−1, 1] after Eq. 9 rounding */
const TOL = 1e-12;

function fail(message: string): never {
  throw new PmctsError('invariant-violation', message);
}

function lse(xs: readonly number[]): number {
  const m = Math.max(...xs);
  return m + Math.log(xs.reduce((s, x) => s + Math.exp(x - m), 0));
}

/** I-B1, I-B5, I-B6 on the current tree and flat encoding */
export function assertParticleTree(search: ParticleMcts): void {
  const view = search.describe();
  const flat = search.flat;
  if (view.length !== flat.nodeCount) fail(`describe() has ${view.length} nodes, the flat tree ${flat.nodeCount}`);
  if (view.length > search.particles * search.iterationBudget + 1) fail('I-B6: node count above N·M + 1');
  let expectedStart = 0;
  for (const node of view) {
    if (!(node.M >= 1) || !Number.isFinite(node.M)) fail(`I-B1: node ${node.index} has M = ${node.M}`);
    if (!(Math.abs(node.v) <= 1 + TOL)) fail(`I-B1: node ${node.index} has v = ${node.v}`);
    if (node.kind === 'terminal' && node.v !== node.rawValue) fail(`I-B1: terminal node ${node.index} has v = ${node.v}, exact ${node.rawValue}`);
    const base = node.index * NODE_WORDS;
    const edgeStart = flat.nodes[base]!;
    const edgeCount = flat.nodes[base + 1]!;
    const kind = flat.nodes[base + 2]!;
    if (edgeStart !== expectedStart) fail(`I-B6: node ${node.index} edges start at ${edgeStart}, expected ${expectedStart}`);
    expectedStart += edgeCount;
    if (edgeCount !== node.children.length) fail(`I-B6: node ${node.index} edge count differs`);
    if ((node.kind === 'expanded' ? KIND_EXPANDED : KIND_TERMINAL) !== kind) fail(`I-B6: node ${node.index} kind differs`);
    if (node.kind === 'terminal' && edgeCount !== 0) fail(`I-B6: terminal node ${node.index} has edges`);
    if (node.parent >= 0 && view[node.parent]!.children.indexOf(node.index) < 0) fail(`Node ${node.index} is not its parent's child`);
    node.children.forEach((c, a) => {
      const slot = flat.child[edgeStart + a]!;
      if ((c === -1 ? NO_CHILD : c) !== slot) fail(`I-B6: child slot ${edgeStart + a} differs`);
      if (c !== -1 && (c <= node.index || view[c]!.parent !== node.index)) fail(`Child ${c} of ${node.index} is inconsistent`);
    });
    if (node.kind === 'expanded') {
      // I-B5: monotone, last = R, support = finite target
      const snapshot = search.snapshotOfNode(node.index);
      if (snapshot === undefined) fail(`I-B5: node ${node.index} has no snapshot`);
      let previous = 0;
      for (let a = 0; a < edgeCount; a++) {
        const t = flat.thresh[edgeStart + a]!;
        if (t < previous) fail(`I-B5: node ${node.index} thresholds decrease at ${a}`);
        const positive = Number.isFinite(snapshot.logTarget[a]!);
        if (positive !== t > previous) fail(`I-B5: node ${node.index} edge ${a} mass ${t - previous} disagrees with π = exp(${snapshot.logTarget[a]})`);
        previous = t;
      }
      if (previous !== THRESHOLD_RESOLUTION) fail(`I-B5: node ${node.index} last threshold ${previous}`);
    }
  }
  if (expectedStart !== flat.edgeCount) fail('I-B6: edge slots are not contiguous');
}

/** I-B2, I-B3, I-B4 on one iteration's trace */
export function assertIterationTrace(trace: IterationTrace, particles: number): void {
  if (trace.particles.length !== particles) fail(`Trace has ${trace.particles.length} particles`);
  // I-B2: survivors partition the particles by final slot, and keep the total weight
  const finalSlot = trace.particles.map((p) => p.slots.at(-1)!);
  const seen = new Set<number>();
  const covered = new Set<number>();
  for (const s of trace.survivors) {
    if (seen.has(s.finalSlot)) fail('I-B2: two survivors share a final edge');
    seen.add(s.finalSlot);
    for (const m of s.members) {
      if (finalSlot[m] !== s.finalSlot) fail(`I-B2: particle ${m} merged into the wrong survivor`);
      covered.add(m);
    }
    const expected = lse(s.members.map((m) => trace.particles[m]!.logWeight));
    if (Math.abs(expected - s.logWeight) > 1e-12 * Math.max(1, Math.abs(expected))) fail('I-B2: merged weight differs from log Σ w');
  }
  if (covered.size !== particles) fail('I-B2: not every particle belongs to a survivor');
  // I-B3
  for (const b of trace.backups) {
    if (Math.abs(b.normalizedSum - 1) > TOL) fail(`I-B3: node ${b.node} normalized weights sum to ${b.normalizedSum}`);
    if (!(b.ess >= 1 - TOL && b.ess <= b.count + TOL)) fail(`I-B3: node ${b.node} ESS ${b.ess} outside [1, ${b.count}]`);
  }
  // I-B4
  if (trace.evaluated > particles) fail('I-B4: more evaluations than particles');
  if (new Set(trace.created).size !== trace.created.length) fail('I-B4: a node was created twice');
}
