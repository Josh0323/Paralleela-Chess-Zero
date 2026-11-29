/**
 * PB-TERM-1 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §12.6): newly created vs revisited terminal nodes
 *
 * F4 root (white to move): f1f8 is checkmate, f1f7 and f1c4 are stalemate. Five particles per iteration, with duplicates and
 * unequal weights. Expected values are derived by hand from the snapshot the selection used
 */

import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/chess/state.js';
import { ParticleMcts, assertIterationTrace, assertParticleTree, type IterationTrace, type PmctsNodeView } from '../../src/pmcts/index.js';
import { F4_FEN } from '../fixtures/mcts.js';
import { scriptedEvaluator } from '../helpers/mcts.js';
import { ScriptedSelector } from '../helpers/pmcts.js';

const close = (actual: number, expected: number, tol = 1e-12) => expect(Math.abs(actual - expected), `${actual} vs ${expected}`).toBeLessThanOrEqual(tol);

describe('PB-TERM-1 terminal trajectories (App. D.1; B3 as amended)', () => {
  it('created terminals start at M = 1 and are not backed up; revisited terminals gain ESS with exact values unchanged', async () => {
    const selector = new ScriptedSelector();
    const evaluator = scriptedEvaluator({ g6h6: { value: 0.25 }, 'g6h6 h8g8': { value: 0.5 } });
    const search = await ParticleMcts.create(ChessState.fromFen(F4_FEN), evaluator, { particles: 5, iterations: 3, seed: 1, selector });
    selector.search = search;
    const run = async (paths: string[][]): Promise<IterationTrace> => {
      selector.next = paths;
      const t = await search.runIteration();
      assertIterationTrace(t, 5);
      assertParticleTree(search);
      return t;
    };
    const byAction = () => new Map<string, PmctsNodeView>(search.describe().slice(1).map((n) => [n.action as string, n]));

    // Iteration 0: a checkmate (twice) and a stalemate are created, plus one evaluated leaf
    const t0 = await run([['f1f8'], ['f1f7'], ['f1f8'], ['g6h6'], ['f1a1']]);
    let nodes = byAction();
    const mate = nodes.get('f1f8')!;
    const stale = nodes.get('f1f7')!;
    expect([mate.kind, mate.rawValue, mate.v, mate.M]).toEqual(['terminal', -1, -1, 1]);
    expect([stale.kind, stale.rawValue, stale.v, stale.M]).toEqual(['terminal', 0, 0, 1]);
    // Created terminal leaves are frontier leaves: reweighted (Eq. 27) and absent from the backup
    expect(t0.particles.map((p) => p.reweighted)).toEqual([true, true, true, true, true]);
    expect(t0.backups.map((b) => b.node)).toEqual([0]);
    expect(t0.survivors.map((x) => x.members)).toEqual([[0, 2], [1], [3], [4]]);

    // Iteration 1: revisit the mate (twice) and the stalemate, create a new stalemate (f1c4), and a depth-2 evaluated leaf
    const before = search.describe();
    const snap = search.snapshotOfNode(0)!;
    const edge = (move: string) => search.stateOfNode(0).legalMoveIds().indexOf(move as never);
    const t1 = await run([['f1f8'], ['f1f7'], ['f1c4'], ['g6h6', 'h8g8'], ['f1f8']]);
    nodes = byAction();

    // d = 1 for terminal trajectories: their weights are the Eq. 7 selection weights, and these equal the snapshot's log π − log q̂
    for (const n of [0, 1, 4]) {
      const p = t1.particles[n]!;
      expect(p.end).toBe('terminal');
      expect(p.reweighted).toBe(false);
      expect(p.logWeight).toBe(p.selectionLogWeight);
    }
    const sel = (move: string) => snap.logTarget[edge(move)]! - snap.logQuantized[edge(move)]!;
    close(t1.particles[0]!.logWeight, sel('f1f8'));
    close(t1.particles[1]!.logWeight, sel('f1f7'));
    // The newly created stalemate is a frontier leaf: reweighted, M = 1, not backed up
    expect(t1.particles[2]!).toMatchObject({ end: 'leaf', reweighted: true });
    const c4 = nodes.get('f1c4')!;
    expect([c4.kind, c4.rawValue, c4.v, c4.M]).toEqual(['terminal', 0, 0, 1]);
    expect(t1.backups.some((b) => b.node === c4.index)).toBe(false);

    // Revisited terminals: one survivor each, ESS 1, return = exact value from their own side; v unchanged, M = 1 + 1
    const backup = new Map(t1.backups.map((b) => [b.node, b]));
    expect(backup.get(mate.index)).toMatchObject({ count: 1, nu: -1, ess: 1 });
    expect(backup.get(stale.index)).toMatchObject({ count: 1, nu: 0, ess: 1 });
    expect([nodes.get('f1f8')!.v, nodes.get('f1f8')!.M]).toEqual([-1, 2]);
    expect([nodes.get('f1f7')!.v, nodes.get('f1f7')!.M]).toEqual([0, 2]);

    // Root: four survivors with unequal weights; returns +1 (mate), 0 (stalemate), 0 (new stalemate), +0.5 (white to move, 0.5)
    expect(t1.survivors.map((x) => x.members)).toEqual([[0, 4], [1], [2], [3]]);
    const w = t1.survivors.map((x) => Math.exp(x.logWeight));
    expect(new Set(w.map((x) => x.toPrecision(12))).size).toBe(4);
    close(t1.survivors[0]!.logWeight, Math.log(2) + sel('f1f8'));
    const sum = w.reduce((a, b) => a + b, 0);
    const wb = w.map((x) => x / sum);
    const returns = [1, 0, 0, 0.5];
    const nu = wb.reduce((a, x, k) => a + x * returns[k]!, 0);
    const ess = 1 / wb.reduce((a, x) => a + x * x, 0);
    close(backup.get(0)!.nu, nu);
    close(backup.get(0)!.ess, ess);
    close(search.describe()[0]!.v, before[0]!.v + ((nu - before[0]!.v) * ess) / (before[0]!.M + ess));
    close(search.describe()[0]!.M, before[0]!.M + ess);

    // Iteration 2: the third visit to the mate raises M to 3 and still leaves v exactly −1
    await run([['f1f8'], ['f1f8'], ['f1f8'], ['f1f7'], ['f1c4']]);
    nodes = byAction();
    expect([nodes.get('f1f8')!.v, nodes.get('f1f8')!.M]).toEqual([-1, 3]);
    expect([nodes.get('f1c4')!.v, nodes.get('f1c4')!.M]).toEqual([0, 2]);
  });
});
