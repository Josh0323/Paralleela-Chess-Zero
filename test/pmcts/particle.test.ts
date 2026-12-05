/**
 * Whole-iteration tests of ParticleMcts (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §9, §12.3–§12.4)
 *
 * PB-ORD-1/2: a full iteration in Alg. 2 order, with unequal weights and duplicate trajectories, against hand-derived values
 * PB-SIGN-1/2: two-player propagation at odd and even depths, with terminal wins, losses and draws
 * PB-DET-1, PB-INV-1, and failure behavior
 */

import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/chess/state.js';
import type { Evaluator } from '../../src/engine/contract.js';
import { ParticleMcts, PmctsError, assertIterationTrace, assertParticleTree, type IterationTrace } from '../../src/pmcts/index.js';
import { F2_FEN, F4_FEN, FOOLS_MATE } from '../fixtures/mcts.js';
import { DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { hashEvaluator } from '../helpers/hash-evaluator.js';
import { scriptedEvaluator } from '../helpers/mcts.js';
import { ScriptedSelector } from '../helpers/pmcts.js';

const close = (actual: number, expected: number, tol = 1e-12) => expect(Math.abs(actual - expected), `${actual} vs ${expected}`).toBeLessThanOrEqual(tol);

async function scripted(root: ChessState, evaluator: Evaluator, particles: number, iterations: number, retrospective = true) {
  const selector = new ScriptedSelector();
  const search = await ParticleMcts.create(root, evaluator, { particles, iterations, seed: 1, selector, ablation: { retrospectiveReweighting: retrospective } });
  selector.search = search;
  return { search, selector };
}

async function step(s: { search: ParticleMcts; selector: ScriptedSelector }, paths: readonly (readonly string[])[]): Promise<IterationTrace> {
  s.selector.next = paths;
  const trace = await s.search.runIteration();
  assertIterationTrace(trace, s.search.particles);
  assertParticleTree(s.search);
  return trace;
}

const edgeOf = (search: ParticleMcts, node: number, move: string) => search.stateOfNode(node).legalMoveIds().indexOf(move as never);

describe('PB-ORD-1 one full iteration with unequal weights and duplicates (Alg. 2 steps 4–14)', () => {
  // Root: e2e4 0.5, d2d4 0.3, g1f3 0.2, every other move 0; values are side-to-move values
  const table = {
    '': { priors: { e2e4: 0.5, d2d4: 0.3, g1f3: 0.2 }, value: 0 },
    e2e4: { value: 0.25 },
    d2d4: { value: -0.5 },
    g1f3: { value: 0.125 },
    'e2e4 e7e5': { value: 0.5 },
    'd2d4 d7d5': { value: -0.25 },
  };

  it('iteration 0: weights, retrospective reweighting, deduplication, ν, ESS and Eq. 9', async () => {
    const s = await scripted(ChessState.initial(), scriptedEvaluator(table), 4, 4);
    const snap = s.search.snapshotOfNode(0)!;
    const e4 = edgeOf(s.search, 0, 'e2e4');
    const d4 = edgeOf(s.search, 0, 'd2d4');
    const nf3 = edgeOf(s.search, 0, 'g1f3');
    // Before any child exists, completed Q is constant, so π_0 = π_θ (Eq. 2 with q̃ = 0)
    close(Math.exp(snap.logTarget[e4]!), 0.5, 1e-15);
    close(Math.exp(snap.logTarget[d4]!), 0.3, 1e-15);
    // Weights are unequal: π/q̂ differs per action because q̂ follows π^(1/1.5)
    const selection = (a: number) => snap.logTarget[a]! - snap.logQuantized[a]!;
    expect(new Set([selection(e4), selection(d4), selection(nf3)]).size).toBe(3);

    const trace = await step(s, [['e2e4'], ['d2d4'], ['e2e4'], ['g1f3']]);

    // Steps 4–6
    trace.particles.forEach((p, n) => close(p.selectionLogWeight, selection([e4, d4, e4, nf3][n]!)));
    // Step 9 by hand: q(root, a) = −v(child) = −0.25, 0.5, −0.125; v_mix ≈ 0; rescale over [−0.25, 0.5]: q̃ = 0, 1, 1/6
    // β = (50 + 1)·0.1 = 5.1; π_1 ∝ π_θ·exp(β q̃) over the three positive actions
    const z = 0.5 + 0.3 * Math.exp(5.1) + 0.2 * Math.exp(5.1 / 6);
    const post = { [e4]: 0.5 / z, [d4]: (0.3 * Math.exp(5.1)) / z, [nf3]: (0.2 * Math.exp(5.1 / 6)) / z };
    // Step 10: log w = log π_1(a) − log q̂(a)
    const final = (a: number) => Math.log(post[a]!) - snap.logQuantized[a]!;
    trace.particles.forEach((p, n) => {
      expect(p.reweighted).toBe(true);
      close(p.logWeight, final([e4, d4, e4, nf3][n]!));
    });
    // Step 11: particles 0 and 2 merge with w = 2·π_1/q̂
    expect(trace.survivors.map((x) => x.members)).toEqual([[0, 2], [1], [3]]);
    close(trace.survivors[0]!.logWeight, Math.log(2) + final(e4));
    // Steps 12–14 at the root (white): returns −0.25, +0.5, −0.125
    const w = [2 * Math.exp(final(e4)), Math.exp(final(d4)), Math.exp(final(nf3))];
    const sum = w[0]! + w[1]! + w[2]!;
    const wb = w.map((x) => x / sum);
    const nu = wb[0]! * -0.25 + wb[1]! * 0.5 + wb[2]! * -0.125;
    const ess = 1 / (wb[0]! ** 2 + wb[1]! ** 2 + wb[2]! ** 2);
    expect(trace.backups.map((b) => b.node)).toEqual([0]);
    close(trace.backups[0]!.nu, nu);
    close(trace.backups[0]!.ess, ess);
    const root = s.search.describe()[0]!;
    close(root.v, (nu * ess) / (1 + ess));
    close(root.M, 1 + ess);
    // New leaves are initialized (v_φ, M = 1) and not updated this iteration (B3)
    const byAction = new Map(s.search.describe().slice(1).map((n) => [n.action, [n.v, n.M]]));
    expect(Object.fromEntries(byAction)).toEqual({ e2e4: [0.25, 1], d2d4: [-0.5, 1], g1f3: [0.125, 1] });
    // Nodes are created in ascending leaf-slot order (§2 step 3)
    const created = trace.created.map((k) => s.search.describe()[k]!.action);
    expect(created).toEqual(['e2e4', 'd2d4', 'g1f3'].sort((a, b) => edgeOf(s.search, 0, a) - edgeOf(s.search, 0, b)));
    expect(trace.evaluated).toBe(3);
  });

  it('iteration 1: depth-2 weights, reweighting at each new parent, and multi-node backup', async () => {
    const s = await scripted(ChessState.initial(), scriptedEvaluator(table), 4, 4);
    await step(s, [['e2e4'], ['d2d4'], ['e2e4'], ['g1f3']]);
    const before = s.search.describe();
    const nE4 = before[0]!.children[edgeOf(s.search, 0, 'e2e4')]!;
    const nD4 = before[0]!.children[edgeOf(s.search, 0, 'd2d4')]!;
    const r = s.search.snapshotOfNode(0)!;
    const sE4 = s.search.snapshotOfNode(nE4)!;
    const sD4 = s.search.snapshotOfNode(nD4)!;
    const a1 = edgeOf(s.search, 0, 'e2e4');
    const b1 = edgeOf(s.search, 0, 'd2d4');
    const a2 = edgeOf(s.search, nE4, 'e7e5');
    const b2 = edgeOf(s.search, nD4, 'd7d5');
    // Both depth-1 nodes have uniform priors over 20 moves and no children, so π = 1/20 there
    close(Math.exp(sE4.logTarget[a2]!), 1 / 20, 1e-15);

    const trace = await step(s, [['e2e4', 'e7e5'], ['d2d4', 'd7d5'], ['e2e4', 'e7e5'], ['g1f3', 'g8f6']]);

    const sel = (n: number) => trace.particles[n]!.selectionLogWeight;
    close(sel(0), r.logTarget[a1]! - r.logQuantized[a1]! + sE4.logTarget[a2]! - sE4.logQuantized[a2]!);
    close(sel(1), r.logTarget[b1]! - r.logQuantized[b1]! + sD4.logTarget[b2]! - sD4.logQuantized[b2]!);
    // Reweighting at the e4 node (black): new child e7e5 with v = 0.5 for white, so q = −0.5; v_mix = (0.25 − 0.5)/2 = −0.125
    // Completed: e7e5 −0.5, others −0.125 → q̃ = 0 and 1; β = 5.1; π_1(e7e5) = 1/(1 + 19e^5.1), π_0 = 1/20
    close(trace.particles[0]!.logWeight - sel(0), Math.log(20 / (1 + 19 * Math.exp(5.1))));
    // At the d4 node: child d7d5 with v = −0.25 for white, q = 0.25; v_mix = (−0.5 + 0.25)/2 = −0.125 → q̃ = 1 and 0
    close(trace.particles[1]!.logWeight - sel(1), Math.log((20 * Math.exp(5.1)) / (19 + Math.exp(5.1))));
    expect(trace.survivors.map((x) => x.members)).toEqual([[0, 2], [1], [3]]);
    // Backup: root returns +0.5 (e7e5 leaf, white to move), −0.25 (d7d5), 0 (g8f6, fallback value); nodes e4 and d4 see one particle each
    const w = trace.survivors.map((x) => Math.exp(x.logWeight));
    const sum = w[0]! + w[1]! + w[2]!;
    const wb = w.map((x) => x / sum);
    const byNode = new Map(trace.backups.map((b) => [b.node, b]));
    close(byNode.get(0)!.nu, wb[0]! * 0.5 + wb[1]! * -0.25 + wb[2]! * 0);
    close(byNode.get(0)!.ess, 1 / (wb[0]! ** 2 + wb[1]! ** 2 + wb[2]! ** 2));
    expect(byNode.get(nE4)).toMatchObject({ nu: -0.5, ess: 1, count: 1 });
    expect(byNode.get(nD4)).toMatchObject({ nu: 0.25, ess: 1, count: 1 });
    const after = s.search.describe();
    const root = byNode.get(0)!;
    close(after[0]!.v, before[0]!.v + ((root.nu - before[0]!.v) * root.ess) / (before[0]!.M + root.ess));
    close(after[0]!.M, before[0]!.M + root.ess);
    close(after[nE4]!.v, 0.25 + (-0.5 - 0.25) / 2);
    close(after[nE4]!.M, 2);
  });
});

describe('PB-ORD-2 commutation and the ablation switch', () => {
  it('reweighting before deduplication equals deduplication before reweighting', async () => {
    const s = await scripted(ChessState.initial(), hashEvaluator(3), 3, 2);
    const trace = await step(s, [['e2e4'], ['e2e4'], ['d2d4']]);
    const p0 = trace.particles[0]!;
    const p1 = trace.particles[1]!;
    const factor = p0.logWeight - p0.selectionLogWeight;
    close(p1.logWeight - p1.selectionLogWeight, factor);
    const dedupThenReweight = Math.log(Math.exp(p0.selectionLogWeight) + Math.exp(p1.selectionLogWeight)) + factor;
    close(trace.survivors[0]!.logWeight, dedupThenReweight);
  });

  it('with reweighting disabled, weights are the selection weights', async () => {
    const s = await scripted(ChessState.initial(), hashEvaluator(3), 3, 2, false);
    const trace = await step(s, [['e2e4'], ['e2e4'], ['d2d4']]);
    for (const p of trace.particles) {
      expect(p.reweighted).toBe(false);
      expect(p.logWeight).toBe(p.selectionLogWeight);
    }
  });
});

describe('PB-SIGN-2 two-player returns at odd and even depths (B1, B5)', () => {
  // One particle, so ν(s_t) is exactly the particle's return and ESS = 1 (Theorem 2)
  const table = {
    f2f3: { value: 0.25 },
    'f2f3 e7e5': { value: 0.5 },
    'f2f3 e7e5 g2g4': { value: -0.75 },
  };

  it("evaluated leaves at depths 1–3 and fool's mate (a loss at depth 4, a win at depth 1)", async () => {
    const s = await scripted(ChessState.initial(), scriptedEvaluator(table), 1, 6);
    const nus = (t: IterationTrace) => t.backups.map((b) => [b.node, b.nu, b.ess]);
    // Depth 1: black-to-move value 0.25 → root (white) −0.25
    expect(nus(await step(s, [FOOLS_MATE.slice(0, 1)]))).toEqual([[0, -0.25, 1]]);
    // Depth 2: white-to-move value 0.5 → root +0.5, node 1 (black) −0.5
    expect(nus(await step(s, [FOOLS_MATE.slice(0, 2)]))).toEqual([
      [0, 0.5, 1],
      [1, -0.5, 1],
    ]);
    // Depth 3: black-to-move −0.75 → root +0.75, node 1 −0.75, node 2 (white) +0.75
    expect(nus(await step(s, [FOOLS_MATE.slice(0, 3)]))).toEqual([
      [0, 0.75, 1],
      [1, -0.75, 1],
      [2, 0.75, 1],
    ]);
    // Depth 4: checkmate, white mated (−1 for white) → root −1, node 1 (black) +1, node 2 (white) −1, node 3 (black) +1
    const mate = await step(s, [[...FOOLS_MATE]]);
    expect(mate.evaluated).toBe(0);
    expect(nus(mate)).toEqual([
      [0, -1, 1],
      [1, 1, 1],
      [2, -1, 1],
      [3, 1, 1],
    ]);
    const terminal = s.search.describe().at(-1)!;
    expect([terminal.kind, terminal.rawValue, terminal.v, terminal.M]).toEqual(['terminal', -1, -1, 1]);
    // Revisiting the existing terminal child: a terminal trajectory (§12.6). No evaluation, no reweighting (d = 1); the terminal
    // node itself is backed up with its exact value (−1 for white), so v stays −1 and M becomes 1 + ESS = 2
    const again = await step(s, [[...FOOLS_MATE]]);
    expect(again.evaluated).toBe(0);
    expect(again.created).toEqual([]);
    expect(again.particles[0]!.reweighted).toBe(false);
    expect(again.particles[0]!.logWeight).toBe(again.particles[0]!.selectionLogWeight);
    expect(nus(again)).toEqual([...nus(mate), [terminal.index, -1, 1]]);
    expect(s.search.describe().at(-1)!).toMatchObject({ v: -1, M: 2 });
  });

  it('a terminal win at depth 1 and a stalemate draw at depth 1', async () => {
    const s = await scripted(ChessState.fromFen(F4_FEN), scriptedEvaluator({}), 2, 2);
    const t = await step(s, [['f1f8'], ['f1f7']]);
    expect(t.evaluated).toBe(0);
    const view = s.search.describe();
    expect(Object.fromEntries(view.slice(1).map((n) => [n.action, [n.kind, n.rawValue]]))).toEqual({
      f1f8: ['terminal', -1],
      f1f7: ['terminal', 0],
    });
    // Root returns: +1 for the mate (black mated), 0 for the stalemate
    const w = t.survivors.map((x) => Math.exp(x.logWeight));
    close(t.backups[0]!.nu, (w[0]! * 1 + w[1]! * 0) / (w[0]! + w[1]!));
  });

  it('a fifty-move draw at depth 1 (F2) and at depth 2', async () => {
    const f2 = await scripted(ChessState.fromFen(F2_FEN), scriptedEvaluator({}), 1, 1);
    const t1 = await step(f2, [['a1a2']]);
    expect(f2.search.stateOfNode(f2.search.describe().findIndex((n) => n.action === 'a1a2')).status()).toMatchObject({ kind: 'draw', reasons: ['fifty-move-rule'] });
    expect(t1.backups[0]).toMatchObject({ nu: 0, ess: 1 });

    const root = ChessState.fromFen('7k/8/6K1/8/8/8/8/R7 w - - 98 80');
    const s = await scripted(root, scriptedEvaluator({ a1a2: { value: 0.5 } }), 1, 2);
    expect((await step(s, [['a1a2']])).backups[0]).toMatchObject({ nu: -0.5 });
    const t2 = await step(s, [['a1a2', 'h8g8']]);
    expect(s.search.stateOfNode(2).status()).toMatchObject({ kind: 'draw', reasons: ['fifty-move-rule'] });
    expect(t2.backups.map((b) => [b.node, b.nu])).toEqual([
      [0, 0],
      [1, 0],
    ]);
  });
});

describe('PB-SIGN-1 a real search finds mate in one', () => {
  it('F4: f1f8 is chosen and its q is +1 from the root', { timeout: 60_000 }, async () => {
    const search = await ParticleMcts.create(ChessState.fromFen(F4_FEN), hashEvaluator(11), { particles: 16, iterations: 12, seed: 565 });
    for (let i = 0; i < 12; i++) {
      assertIterationTrace(await search.runIteration(), 16);
      assertParticleTree(search);
    }
    const out = search.rootOutput();
    expect(out.move).toBe('f1f8');
    expect(out.children.find((c) => c.move === 'f1f8')!.q).toBe(1);
  });
});

describe('PB-DET-1 and PB-INV-1', () => {
  it('the same seed gives identical traces and trees; another seed differs', { timeout: 60_000 }, async () => {
    const run = async (seed: number) => {
      const search = await ParticleMcts.create(ChessState.initial(), hashEvaluator(5), { particles: 16, iterations: 6, seed });
      const traces = await search.run();
      return { traces, view: search.describe(), out: search.rootOutput() };
    };
    const a = await run(42);
    const b = await run(42);
    const c = await run(43);
    expect(b).toEqual(a);
    expect(c.view).not.toEqual(a.view);
  });

  it('invariants hold after every iteration on every fixture root, and M never decreases', { timeout: 60_000 }, async () => {
    for (const [name, root] of DESCENT_ROOTS) {
      const search = await ParticleMcts.create(root, hashEvaluator(9), { particles: 16, iterations: 10, seed: 7 });
      let previous = search.describe().map((n) => n.M);
      for (let i = 0; i < 10; i++) {
        assertIterationTrace(await search.runIteration(), 16);
        assertParticleTree(search);
        const now = search.describe().map((n) => n.M);
        previous.forEach((m, k) => expect(now[k]!, name).toBeGreaterThanOrEqual(m));
        previous = now;
      }
      expect(search.nodeCount, name).toBeLessThanOrEqual(16 * 10 + 1);
    }
  });
});

describe('failure behavior', () => {
  it('rejects a terminal root, bad options and an out-of-range counter', async () => {
    const mated = FOOLS_MATE.reduce((s, m) => s.play(m), ChessState.initial());
    await expect(ParticleMcts.create(mated, hashEvaluator(1), { particles: 1, iterations: 1, seed: 0 })).rejects.toMatchObject({ code: 'terminal-root' });
    await expect(ParticleMcts.create(ChessState.initial(), hashEvaluator(1), { particles: 0, iterations: 1, seed: 0 })).rejects.toMatchObject({ code: 'invalid-options' });
    await expect(ParticleMcts.create(ChessState.initial(), hashEvaluator(1), { particles: 1, iterations: 1, seed: -1 })).rejects.toMatchObject({ code: 'invalid-options' });
    await expect(
      ParticleMcts.create(ChessState.initial(), hashEvaluator(1), { particles: 2 ** 16, iterations: 2, seed: 0, maxDepth: 2 ** 16 }),
    ).rejects.toMatchObject({ code: 'rng-range' });
  });

  it('stops at the iteration budget', async () => {
    const search = await ParticleMcts.create(ChessState.initial(), hashEvaluator(1), { particles: 2, iterations: 1, seed: 0 });
    await search.runIteration();
    await expect(search.runIteration()).rejects.toMatchObject({ code: 'budget-exhausted' });
  });

  it('a failing evaluator leaves the tree unchanged and the search usable', async () => {
    const inner = hashEvaluator(2);
    let fail = false;
    const evaluator: Evaluator = { evaluate: (states) => (fail ? Promise.reject(new Error('boom')) : inner.evaluate(states)), dispose: async () => {} };
    const search = await ParticleMcts.create(ChessState.initial(), evaluator, { particles: 4, iterations: 3, seed: 1 });
    await search.runIteration();
    const view = search.describe();
    fail = true;
    await expect(search.runIteration()).rejects.toThrow('boom');
    expect(search.describe()).toEqual(view);
    expect(search.iterations).toBe(1);
    fail = false;
    await search.runIteration();
    expect(search.iterations).toBe(2);
  });

  it('PmctsError carries its code', () => {
    expect(new PmctsError('rng-range', 'x').code).toBe('rng-range');
  });
});
