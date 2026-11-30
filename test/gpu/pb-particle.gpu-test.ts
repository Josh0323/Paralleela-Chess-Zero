/**
 * Phase B GPU suite (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §9): concurrent particle traversal on real WebGPU hardware
 *
 * PB-G1  per-iteration path equality: on every iteration of real searches, the GPU's paths, lengths and ends byte-equal the CPU's
 * PB-G2  whole-search equality: the same search with the GPU selector and with the CPU selector gives identical traces, trees,
 *        root outputs and evaluator call sequences
 * PB-G3  determinism: repeated dispatches are byte-identical
 * PB-G4  mirror equality: the GPU node, child and threshold buffers equal the CPU encoding at every selection
 * PB-G5  depth overflow, counter range and capacity errors are raised, never truncated
 * PB-M1/M2 mutants (u ≤ T_a; counter + 1) must be detected
 */

import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/chess/state.js';
import type { Evaluator } from '../../src/engine/contract.js';
import { hash32 } from '../../src/engine/rng.js';
import { GpuParticleError, GpuParticleSelector } from '../../src/gpu/particle-select.js';
import { PARTICLE_WGSL } from '../../src/gpu/particle-select.wgsl.js';
import {
  FlatTree,
  ParticleMcts,
  PmctsError,
  THRESHOLD_RESOLUTION as R,
  assertIterationTrace,
  assertParticleTree,
  drawCounter,
  drawU,
  particleCapacity,
  selectOnCpu,
  type ParticleSelector,
  type PmctsNode,
  type SelectionRequest,
  type SelectionResult,
} from '../../src/pmcts/index.js';
import { DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { hashEvaluator } from '../helpers/gpu.js';
import { chainTree } from '../helpers/pmcts.js';
import { useGpu, writeReport } from './harness.js';

const gpu = useGpu();
const SEEDS = [1, 565, 0xdeadbeef];
/** Iterations per search by particle count: up to 50, fewer at large N to bound CPU expansion time */
const ITERATIONS: Readonly<Record<number, number>> = { 1: 50, 16: 50, 64: 20, 256: 8 };

function sameResult(a: SelectionResult, b: SelectionResult): boolean {
  const eq = (x: Uint32Array, y: Uint32Array) => x.length === y.length && x.every((v, k) => v === y[k]);
  return eq(a.paths, b.paths) && eq(a.lengths, b.lengths) && eq(a.ends, b.ends);
}

/** Runs the GPU selector and the CPU reference on every request, checks equality and the mirror, and returns the CPU result */
class ComparingSelector implements ParticleSelector {
  readonly name = 'comparing';
  readonly gpu: GpuParticleSelector;
  compared = 0;
  mismatches = 0;
  checkMirror: boolean;

  constructor(selector: GpuParticleSelector, checkMirror = true) {
    this.gpu = selector;
    this.checkMirror = checkMirror;
  }

  async select(request: SelectionRequest): Promise<SelectionResult> {
    const cpu = selectOnCpu(request);
    const g = await this.gpu.select(request);
    this.compared++;
    if (!sameResult(cpu, g)) this.mismatches++;
    if (this.checkMirror) {
      const { tree } = request;
      const mirror = await this.gpu.readMirror(tree.nodeCount, tree.edgeCount);
      expect(Array.from(mirror.nodes)).toEqual(Array.from(tree.nodes.subarray(0, tree.nodeCount * 4)));
      expect(Array.from(mirror.child)).toEqual(Array.from(tree.child.subarray(0, tree.edgeCount)));
      expect(Array.from(mirror.thresh)).toEqual(Array.from(tree.thresh.subarray(0, tree.edgeCount)));
    }
    return cpu;
  }
}

/** Records every evaluator call as the list of move histories it evaluated */
function recording(inner: Evaluator): { evaluator: Evaluator; calls: string[][] } {
  const calls: string[][] = [];
  return {
    calls,
    evaluator: {
      evaluate: (states) => {
        calls.push(states.map((s) => s.history().join(' ')));
        return inner.evaluate(states);
      },
      dispose: async () => {},
    },
  };
}

describe('PB-G1 and PB-G4: per-iteration path and mirror equality over real searches', () => {
  it('every iteration of every root × N × seed', async () => {
    const { device, acquired } = gpu.ctx();
    const summary: { key: string; compared: number; mismatches: number; nodes: number }[] = [];
    for (const [rootName, root] of DESCENT_ROOTS) {
      for (const particles of [1, 16, 64, 256]) {
        for (const seed of SEEDS) {
          const iterations = ITERATIONS[particles]!;
          const g = await GpuParticleSelector.create(device, particleCapacity({ particles, iterations }));
          // The mirror readback is checked on the smaller searches; the path comparison on all of them
          const selector = new ComparingSelector(g, particles <= 64 && seed === SEEDS[0]);
          try {
            const search = await ParticleMcts.create(root, hashEvaluator(seed ^ 0x9e3779b9), { particles, iterations, seed, selector });
            for (let i = 0; i < iterations; i++) assertIterationTrace(await search.runIteration(), particles);
            assertParticleTree(search);
            summary.push({ key: `${rootName}|N${particles}|s${seed}`, compared: selector.compared, mismatches: selector.mismatches, nodes: search.nodeCount });
          } finally {
            g.destroy();
          }
        }
      }
    }
    await writeReport('pb-g1-path-equality', { adapter: acquired.adapter, summary });
    const compared = summary.reduce((s, x) => s + x.compared, 0);
    expect(summary.filter((x) => x.mismatches > 0)).toEqual([]);
    expect(compared).toBe(6 * 3 * (50 + 50 + 20 + 8));
  });
});

describe('PB-G2: whole-search equality with the shared orchestration', () => {
  it('GPU-selected and CPU-selected searches are identical: traces, trees, root outputs and evaluator calls', async () => {
    const { device } = gpu.ctx();
    let searches = 0;
    for (const [rootName, root] of DESCENT_ROOTS) {
      for (const particles of [16, 64]) {
        const iterations = 20;
        const seed = 565;
        const run = async (selector: ParticleSelector | undefined) => {
          const rec = recording(hashEvaluator(77));
          const search = await ParticleMcts.create(root, rec.evaluator, { particles, iterations, seed, ...(selector === undefined ? {} : { selector }) });
          const traces = await search.run();
          return { traces, view: search.describe(), out: search.rootOutput(), calls: rec.calls };
        };
        const g = await GpuParticleSelector.create(device, particleCapacity({ particles, iterations }));
        try {
          const onGpu = await run(g);
          const onCpu = await run(undefined);
          expect(onGpu, `${rootName} N${particles}`).toEqual(onCpu);
          searches++;
        } finally {
          g.destroy();
        }
      }
    }
    expect(searches).toBe(12);
  });
});

describe('PB-G3: determinism', () => {
  it('three dispatches of the same request are byte-identical', async () => {
    const { device } = gpu.ctx();
    const particles = 256;
    const g = await GpuParticleSelector.create(device, particleCapacity({ particles, iterations: 4 }));
    try {
      let captured: SelectionRequest | null = null;
      const capture: ParticleSelector = { name: 'capture', select: async (r) => ((captured = r), g.select(r)) };
      const search = await ParticleMcts.create(DESCENT_ROOTS[2]![1], hashEvaluator(3), { particles, iterations: 4, seed: 9, selector: capture });
      await search.run(3);
      // The captured request's tree has changed since that selection, so the first dispatch re-uploads every node
      const base = captured! as SelectionRequest;
      const all = Array.from({ length: base.tree.nodeCount }, (_, k) => k);
      const request = { ...base, dirty: [] };
      const a = await g.select({ ...base, dirty: all });
      const b = await g.select(request);
      const c = await g.select(request);
      expect(sameResult(a, b) && sameResult(b, c)).toBe(true);
      expect(sameResult(a, selectOnCpu(request))).toBe(true);
    } finally {
      g.destroy();
    }
  });
});

describe('PB-G5: errors are raised, not truncated', () => {
  it('a walk of exactly D steps passes and D + 1 raises depth-overflow, as on the CPU', async () => {
    const { device } = gpu.ctx();
    const flat = chainTree(10);
    const capacity = (maxDepth: number) => ({ nodes: flat.nodeCapacity, edges: flat.edgeCapacity, particles: 3, maxDepth });
    const ok = await GpuParticleSelector.create(device, capacity(10));
    const short = await GpuParticleSelector.create(device, capacity(9));
    try {
      const request = { tree: flat, dirty: [], iteration: 0, particles: 3, maxDepth: 10, key: 1 };
      const result = await ok.select(request);
      expect(sameResult(result, selectOnCpu(request))).toBe(true);
      expect(Array.from(result.lengths)).toEqual([10, 10, 10]);
      await expect(short.select({ ...request, maxDepth: 9 })).rejects.toMatchObject({ name: 'PmctsError', code: 'depth-overflow' });
    } finally {
      ok.destroy();
      short.destroy();
    }
  });

  it('rejects an out-of-range counter and a tree above capacity before dispatch', async () => {
    const { device } = gpu.ctx();
    const flat = chainTree(4);
    const g = await GpuParticleSelector.create(device, { nodes: flat.nodeCapacity, edges: flat.edgeCapacity, particles: 2, maxDepth: 8 });
    try {
      await expect(g.select({ tree: flat, dirty: [], iteration: 2 ** 28, particles: 2, maxDepth: 8, key: 1 })).rejects.toBeInstanceOf(PmctsError);
      const big = chainTree(20);
      await expect(g.select({ tree: big, dirty: [], iteration: 0, particles: 2, maxDepth: 8, key: 1 })).rejects.toBeInstanceOf(GpuParticleError);
    } finally {
      g.destroy();
    }
  });
});

describe('PB-M1/M2: mutants are detected', () => {
  it('M1 (u ≤ T_a): a threshold equal to a particle draw selects the wrong edge', async () => {
    const { device } = gpu.ctx();
    const key = hash32(565);
    const u = drawU(key, drawCounter(0, 1, 4, 0, 0));
    // Root with two leaf edges; T_0 = u, so the exact rule picks edge 1 and the mutant edge 0
    const flat = new FlatTree(1);
    const { index, edgeStart } = flat.addNode('expanded', 2);
    flat.setThresholds({ index, edgeStart, actions: ['a', 'b'] } as unknown as PmctsNode, new Uint32Array([u, R]));
    const request = { tree: flat, dirty: [], iteration: 0, particles: 1, maxDepth: 4, key };
    const capacity = { nodes: flat.nodeCapacity, edges: flat.edgeCapacity, particles: 1, maxDepth: 4 };
    const wgsl = PARTICLE_WGSL.replace('u < thresh[slot]', 'u <= thresh[slot]');
    expect(wgsl).not.toBe(PARTICLE_WGSL);
    const exact = await GpuParticleSelector.create(device, capacity);
    const mutant = await GpuParticleSelector.create(device, capacity, { wgsl });
    try {
      expect((await exact.select(request)).paths[0]).toBe(1);
      expect(selectOnCpu(request).paths[0]).toBe(1);
      expect((await mutant.select(request)).paths[0]).toBe(0);
    } finally {
      exact.destroy();
      mutant.destroy();
    }
  });

  it('M2 (counter + 1): paths differ from the CPU on a real search snapshot', async () => {
    const { device } = gpu.ctx();
    const wgsl = PARTICLE_WGSL.replace('params.ctrBase + base + t)', 'params.ctrBase + base + t + 1u)');
    expect(wgsl).not.toBe(PARTICLE_WGSL);
    const particles = 64;
    const mutant = await GpuParticleSelector.create(device, particleCapacity({ particles, iterations: 6 }), { wgsl });
    try {
      const selector = new ComparingSelector(mutant, false);
      const search = await ParticleMcts.create(ChessState.initial(), hashEvaluator(4), { particles, iterations: 6, seed: 2, selector });
      await search.run();
      expect(selector.mismatches).toBeGreaterThan(0);
    } finally {
      mutant.destroy();
    }
  });
});
