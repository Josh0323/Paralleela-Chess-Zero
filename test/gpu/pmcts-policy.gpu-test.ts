// P1: the GPU's node policy, thresholds and log q̂ against src/pmcts's float64 nodePolicy and quantizeProposal
// Run: PCZ_GPU_ADAPTER="<dawn adapter name>" PCZ_GPU_BACKEND=<d3d12|vulkan|metal> npx vitest run --config vitest.gpu.config.ts test/gpu/pmcts-policy.gpu-test.ts

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import type { AcquiredDevice } from '../../src/gpu/device.js';
import { GpuChessRules } from '../../src/gpu/chess/rules.js';
import { GpuPmctsKernels } from '../../src/gpu/pmcts/kernels.js';
import { EDGE_DATA, EDGE_WORDS, LOG_ZERO, NODE_WORDS, STAT, STAT_WORDS } from '../../src/gpu/pmcts/layout.js';
import { createRng } from '../../src/index.js';
import { KIND_EXPANDED, KIND_TERMINAL, NO_CHILD, PMCTS_ETA, THRESHOLD_RESOLUTION } from '../../src/pmcts/config.js';
import { nodePolicy, type ChildStats } from '../../src/pmcts/policy.js';
import { quantizeProposal } from '../../src/pmcts/thresholds.js';
import { acquire, loadDawn } from './harness.js';

let acquired: AcquiredDevice | null = null;
let kernels: GpuPmctsKernels | null = null;
let setupError: unknown = null;

beforeAll(async () => {
  try {
    acquired = await acquire(await loadDawn());
    kernels = await GpuPmctsKernels.create(await GpuChessRules.create(acquired.device));
  } catch (error) {
    setupError = error;
  }
});
afterAll(() => acquired?.device.destroy());

function gpu(): GpuPmctsKernels {
  if (setupError !== null) throw setupError;
  if (kernels === null) throw new Error('GPU PMCTS kernels are not ready');
  return kernels;
}

interface Case {
  readonly priors: number[];
  readonly rawValue: number;
  readonly children: (ChildStats & { v: number })[] | null[];
}

// Random parents: a few edges to the most legal moves, some zero priors, some children with values and real-valued counts
function cases(seed: number, count: number): { parents: Case[]; nodes: Uint32Array; child: Uint32Array; stats: Float32Array; edges: Uint32Array; list: Uint32Array } {
  const rng = createRng(seed);
  const f = Math.fround;
  const parents: Case[] = [];
  const nodeWords: number[] = [];
  const childSlots: number[] = [];
  const statValues: number[] = [];
  const edgeValues = new DataView(new ArrayBuffer(count * 218 * EDGE_WORDS * 4));
  const list: number[] = [];
  let edgeCount = 0;
  const addNode = (header: number[], stat: [number, number, number]): number => {
    nodeWords.push(...header);
    statValues.push(stat[0], stat[1], stat[2], 0);
    return nodeWords.length / NODE_WORDS - 1;
  };
  for (let c = 0; c < count; c++) {
    const k = c % 7 === 0 ? 1 + Math.floor(rng() * 218) : 1 + Math.floor(rng() * 40);
    const weights: number[] = Array.from({ length: k }, () => (rng() < 0.15 ? 0 : rng() ** 3));
    if (!weights.some((w) => w > 0)) weights[0] = 1;
    const total = weights.reduce((s, w) => s + w, 0);
    const priors = weights.map((w) => f(w / total));
    const rawValue = f(rng() * 2 - 1);
    const parent = addNode([edgeCount, k, KIND_EXPANDED, 0], [rawValue, rawValue, 1]);
    list.push(parent);
    const children: (ChildStats & { v: number } | null)[] = [];
    for (let a = 0; a < k; a++) {
      edgeValues.setFloat32((edgeCount + a) * EDGE_WORDS * 4 + EDGE_DATA.prior * 4, priors[a]!, true);
      if (priors[a]! > 0 && rng() < 0.4) {
        const v = f(rng() * 2 - 1);
        const M = f(1 + rng() * 30);
        childSlots.push(addNode([0, 0, KIND_TERMINAL, 0], [v, v, M]));
        children.push({ q: -v, visits: M, v });
      } else {
        childSlots.push(NO_CHILD);
        children.push(null);
      }
    }
    edgeCount += k;
    parents.push({ priors, rawValue, children: children as Case['children'] });
  }
  return {
    parents,
    nodes: Uint32Array.from(nodeWords),
    child: Uint32Array.from(childSlots),
    stats: Float32Array.from(statValues),
    edges: new Uint32Array(edgeValues.buffer, 0, edgeCount * EDGE_WORDS),
    list: Uint32Array.from(list),
  };
}

describe('refresh_policies', () => {
  it('matches nodePolicy and quantizeProposal to float32 precision on 600 random nodes', async () => {
    const data = cases(565, 600);
    const k = gpu();
    const rules = k.rules;
    const owned = {
      nodes: rules.upload(data.nodes, 'nodes'),
      child: rules.upload(data.child, 'child'),
      thresh: rules.createBuffer(data.child.length * 4, 'thresh'),
      stats: rules.upload(new Uint32Array(data.stats.buffer), 'stats'),
      edges: rules.upload(data.edges, 'edges'),
    };
    const list = rules.upload(data.list, 'list');
    try {
      await k.refreshPolicies(owned, list, data.list.length);
      const thresh = await rules.read(owned.thresh, data.child.length);
      const edges = new Float32Array((await rules.read(owned.edges, data.edges.length)).buffer);

      let worstTarget = 0;
      let worstThreshold = 0;
      let worstQuantized = 0;
      const problems: string[] = [];
      let slot = 0;
      data.parents.forEach((parent, p) => {
        const policy = nodePolicy({ priors: parent.priors, rawValue: parent.rawValue, children: parent.children, eta: PMCTS_ETA });
        const expected = quantizeProposal(policy.logTarget, policy.logProposal);
        parent.priors.forEach((prior, a) => {
          const s = slot + a;
          const logTarget = edges[s * EDGE_WORDS + EDGE_DATA.logTarget]!;
          const logQuantized = edges[s * EDGE_WORDS + EDGE_DATA.logQuantized]!;
          const mass = thresh[s]! - (a === 0 ? 0 : thresh[s - 1]!);
          if (prior === 0) {
            if (logTarget !== Math.fround(LOG_ZERO) || mass !== 0) problems.push(`node ${p} edge ${a}: zero prior got mass ${mass}`);
            return;
          }
          worstTarget = Math.max(worstTarget, Math.abs(logTarget - policy.logTarget[a]!));
          worstThreshold = Math.max(worstThreshold, Math.abs(thresh[s]! - expected.thresholds[a]!));
          worstQuantized = Math.max(worstQuantized, Math.abs(logQuantized - Math.log(mass / THRESHOLD_RESOLUTION)));
          if (mass < 1) problems.push(`node ${p} edge ${a}: positive prior got mass ${mass}`);
        });
        if (thresh[slot + parent.priors.length - 1] !== THRESHOLD_RESOLUTION) problems.push(`node ${p}: last threshold is not R`);
        slot += parent.priors.length;
      });
      expect(problems.slice(0, 5)).toEqual([]);
      expect(worstTarget).toBeLessThan(1e-4);
      expect(worstQuantized).toBeLessThan(1e-5);
      // Out of R = 2^24 draws per node; a threshold that is off by d changes a draw with probability d / 2^24
      expect(worstThreshold).toBeLessThanOrEqual(64);
      console.log(`refresh_policies: worst |Δ log π| ${worstTarget.toExponential(2)}, worst |Δ threshold| ${worstThreshold}`);
    } finally {
      for (const buffer of [...Object.values(owned), list]) buffer.destroy();
    }
  });
});
