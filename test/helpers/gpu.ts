/**
 * Test-only helpers for the GPU selection module: real search trees, a deterministic non-uniform evaluator,
 * synthetic tree builders, and an independent decoder of the snapshot bytes
 *
 * The decoder reads the bytes with its own DataView code and its own move-key arithmetic, so it does not reuse the serializer's logic
 */

import { expect } from 'vitest';

import { ChessState, createRng, hash32, type Evaluator, type MoveId } from '../../src/index.js';
import { SerialMcts, type MctsOptions, type TreeView } from '../../src/mcts/index.js';
import { GpuSelectionError, type GpuSelectionErrorCode } from '../../src/gpu/errors.js';
import type { EdgeInput, TreeInput } from '../../src/gpu/snapshot.js';

/** Grows a SerialMcts tree for budget simulations and returns its plain-data view */
export async function searchTree(root: ChessState, evaluator: Evaluator, budget: number, options: MctsOptions): Promise<TreeView> {
  const search = await SerialMcts.create(root, evaluator, options);
  await search.runSimulations(budget);
  return search.describe();
}

function hashString(text: string, seed: number): number {
  let h = hash32(seed >>> 0);
  for (let i = 0; i < text.length; i++) h = hash32((h ^ text.charCodeAt(i)) >>> 0);
  return h;
}

/**
 * A deterministic, non-uniform evaluator that satisfies the engine contract
 *
 * Priors are hashed weights in [1, 1000] divided by their sum; w and l are multiples of 1/256, so w − l is exact in f64 and f32
 */
export function hashEvaluator(seed: number): Evaluator {
  return {
    async evaluate(states) {
      return states.map((state) => {
        const path = state.history().join(' ');
        const legal = state.legalMoveIds();
        const weights = legal.map((move) => 1 + (hashString(`${path}|${move}`, seed) % 1000));
        const sum = weights.reduce((total, x) => total + x, 0);
        const priors = weights.map((x) => x / sum);
        const h = hashString(path, seed ^ 0x5bd1e995);
        const w = (h & 0xff) / 256;
        const l = Math.min(((h >>> 8) & 0xff) / 256, 1 - w);
        return { priors: new Map(legal.map((move, i) => [move, priors[i]!])), wdl: { w, d: 1 - w - l, l } };
      });
    },
    async dispose() {},
  };
}

/** count positions reached by up to maxPlies seeded random legal moves from the initial position, all ongoing */
export function randomPositions(seed: number, count: number, maxPlies: number): ChessState[] {
  const rng = createRng(seed);
  const out: ChessState[] = [];
  while (out.length < count) {
    let state = ChessState.initial();
    const plies = Math.floor(rng() * (maxPlies + 1));
    for (let i = 0; i < plies && state.status().kind === 'ongoing'; i++) {
      const legal = state.legalMoveIds();
      state = state.play(legal[Math.floor(rng() * legal.length)]!);
    }
    if (state.status().kind === 'ongoing') out.push(state);
  }
  return out;
}

/** A synthetic expanded node; edges get child leaves when visited, so CPU invariant I2 holds */
export function expanded(edges: readonly EdgeInput[]): TreeInput {
  return { kind: 'expanded', edges };
}

export const terminal = (): TreeInput => ({ kind: 'terminal', edges: [] });

/** An edge whose child is a terminal leaf when visited, so the statistics can be chosen freely */
export function edgeOf(action: string, prior: number, visits = 0, totalValue = 0): EdgeInput {
  return { action: action as MoveId, prior, visits, totalValue, child: visits === 0 ? null : terminal() };
}

/** Every structural string [a-h][1-8][a-h][1-8][bnqr]?, generated independently of the module under test */
export function allStructuralStrings(): string[] {
  const files = 'abcdefgh';
  const ranks = '12345678';
  const out: string[] = [];
  for (const ff of files) for (const fr of ranks) for (const tf of files) for (const tr of ranks) {
    for (const p of ['', 'b', 'n', 'q', 'r']) out.push(ff + fr + tf + tr + p);
  }
  return out;
}

export interface DecodedEdge {
  readonly action: string;
  readonly prior32: number;
  readonly totalValue32: number;
  readonly visits: number;
  readonly child: number;
  readonly key: number;
}

export interface DecodedNode {
  readonly edgeStart: number;
  readonly edgeCount: number;
  readonly kind: number;
  readonly visitSum: number;
  readonly parentNode: number;
  readonly parentEdgeLocal: number;
  readonly depth: number;
  readonly flags: number;
  readonly edges: readonly DecodedEdge[];
}

/** Decodes snapshot bytes with an independent reader: 32-byte headers, 20-byte edges, little-endian */
export function decodeSnapshot(nodeBytes: Uint8Array, edgeBytes: Uint8Array): DecodedNode[] {
  expect(nodeBytes.byteLength % 32).toBe(0);
  expect(edgeBytes.byteLength % 20).toBe(0);
  const nv = new DataView(nodeBytes.buffer, nodeBytes.byteOffset, nodeBytes.byteLength);
  const ev = new DataView(edgeBytes.buffer, edgeBytes.byteOffset, edgeBytes.byteLength);
  const nodes: DecodedNode[] = [];
  for (let i = 0; i < nodeBytes.byteLength / 32; i++) {
    const w = (k: number) => nv.getUint32(i * 32 + 4 * k, true);
    const edgeStart = w(0);
    const edgeCount = w(1);
    const edges: DecodedEdge[] = [];
    for (let s = edgeStart; s < edgeStart + edgeCount; s++) {
      const key = ev.getUint32(s * 20 + 16, true);
      edges.push({
        prior32: ev.getFloat32(s * 20, true),
        totalValue32: ev.getFloat32(s * 20 + 4, true),
        visits: ev.getUint32(s * 20 + 8, true),
        child: ev.getUint32(s * 20 + 12, true),
        key,
        action: keyToString(key),
      });
    }
    nodes.push({ edgeStart, edgeCount, kind: w(2), visitSum: w(3), parentNode: w(4), parentEdgeLocal: w(5), depth: w(6), flags: w(7), edges });
  }
  return nodes;
}

// Independent inverse of the move-key encoding
function keyToString(key: number): string {
  const p = key % 5;
  const sq = Math.floor(key / 5);
  const [ff, fr, tf, tr] = [(sq >> 9) & 7, (sq >> 6) & 7, (sq >> 3) & 7, sq & 7];
  return 'abcdefgh'[ff]! + '12345678'[fr]! + 'abcdefgh'[tf]! + '12345678'[tr]! + ['', 'b', 'n', 'q', 'r'][p]!;
}

/** The nodes of a tree in breadth-first order, children in edge order, computed independently of the serializer */
export function breadthFirst(root: TreeInput): TreeInput[] {
  const order: TreeInput[] = [root];
  for (let i = 0; i < order.length; i++) {
    for (const edge of order[i]!.edges) if (edge.child !== null) order.push(edge.child);
  }
  return order;
}

export function expectGpuError(action: () => unknown, code: GpuSelectionErrorCode): GpuSelectionError {
  let caught: unknown;
  try {
    action();
  } catch (error) {
    caught = error;
  }
  expect(caught, `expected GpuSelectionError '${code}'`).toBeInstanceOf(GpuSelectionError);
  expect((caught as GpuSelectionError).code).toBe(code);
  return caught as GpuSelectionError;
}
