/**
 * SER-2, SER-3 and SER-4 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3, §9.1): the serializer's layout, round trip and rejections
 *
 * Real trees come from SerialMcts.describe(), so the CPU search is used exactly as it is
 * Every byte is checked with the independent decoder in test/helpers/gpu.ts rather than with the serializer's own readers
 */

import { describe, expect, it } from 'vitest';

import {
  ChessState,
  PMCTS_V4_TABLE1_PUCT,
  UniformEvaluator,
  createEdgeStats,
  parentVisitCount,
  parseMoveId,
  selectPuctAction,
  type ActionEdge,
  type MoveId,
} from '../../src/index.js';
import type { MctsOptions, TreeView } from '../../src/mcts/index.js';
import {
  FLAG_PRIOR_F32_COLLISION,
  FLAG_SUBNORMAL_PRIOR,
  MAX_EDGES_PER_NODE,
  MAX_VISITS,
  NODE,
  NODE_KIND_EXPANDED,
  NODE_KIND_TERMINAL,
  NONE,
} from '../../src/gpu/layout.js';
import { serializeTree, nodeActionEdges, readNodeField, type IndexedTree, type TreeInput } from '../../src/gpu/snapshot.js';
import { C1, F2_FEN, F3_MOVES, F4_FEN, F5_TABLE, F6_TABLE } from '../fixtures/mcts.js';
import { scriptedEvaluator } from '../helpers/mcts.js';
import {
  allStructuralStrings,
  breadthFirst,
  decodeSnapshot,
  edgeOf,
  expanded,
  expectGpuError,
  hashEvaluator,
  randomPositions,
  searchTree,
  terminal,
} from '../helpers/gpu.js';

function isCanonical(text: string): boolean {
  try {
    parseMoveId(text);
    return true;
  } catch {
    return false;
  }
}

const TABLE1: MctsOptions ={ puct: { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 } };
const F3_ROOT = F3_MOVES.reduce((state, move) => state.play(move), ChessState.initial());

interface Case {
  readonly name: string;
  readonly tree: () => Promise<TreeView>;
}

const CASES: Case[] = [
  { name: 'F1 initial position, uniform, 50', tree: () => searchTree(ChessState.initial(), new UniformEvaluator(), 50, C1) },
  { name: 'F2 checkmate and fifty-move draws, 40', tree: () => searchTree(ChessState.fromFen(F2_FEN), new UniformEvaluator(), 40, C1) },
  { name: 'F3 threefold repetition, 40', tree: () => searchTree(F3_ROOT, new UniformEvaluator(), 40, C1) },
  { name: 'F4 stalemate and mate, 40', tree: () => searchTree(ChessState.fromFen(F4_FEN), new UniformEvaluator(), 40, C1) },
  { name: 'F5 scripted multi-ply, 30', tree: () => searchTree(ChessState.initial(), scriptedEvaluator(F5_TABLE), 30, C1) },
  { name: 'F6 transpositions, 30', tree: () => searchTree(ChessState.initial(), scriptedEvaluator(F6_TABLE), 30, C1) },
  { name: 'initial position, hash evaluator, Table 1, 800', tree: () => searchTree(ChessState.initial(), hashEvaluator(1), 800, TABLE1) },
  { name: 'initial position, uniform, Table 1, 800', tree: () => searchTree(ChessState.initial(), new UniformEvaluator(), 800, TABLE1) },
  ...randomPositions(11, 12, 60).map(
    (state, i): Case => ({ name: `random position ${i}, hash evaluator, 120`, tree: () => searchTree(state, hashEvaluator(i), 120, i % 2 ? TABLE1 : C1) }),
  ),
];

function expectedFlags(edges: readonly { prior: number }[]): number {
  let flags = 0;
  for (const a of edges) {
    if (a.prior > 0 && Math.fround(a.prior) < 2 ** -126) flags |= FLAG_SUBNORMAL_PRIOR;
    for (const b of edges) if (a.prior !== b.prior && Math.fround(a.prior) === Math.fround(b.prior)) flags |= FLAG_PRIOR_F32_COLLISION;
  }
  return flags;
}

/** SER-2 and SER-3 for one tree */
function checkSnapshot(view: TreeInput, tree: IndexedTree): void {
  const order = breadthFirst(view);
  const decoded = decodeSnapshot(tree.nodeBytes, tree.edgeBytes);
  const indexOf = new Map(order.map((node, i) => [node, i]));
  expect(tree.nodeCount).toBe(order.length);
  expect(decoded).toHaveLength(order.length);
  expect(tree.edgeCount).toBe(order.reduce((sum, node) => sum + node.edges.length, 0));

  let nextEdge = 0;
  let maxVisitSum = 0;
  let maxEdgeCount = 0;
  order.forEach((node, i) => {
    const d = decoded[i]!;
    // Contiguous edges in breadth-first node order
    expect(d.edgeStart).toBe(nextEdge);
    expect(d.edgeCount).toBe(node.edges.length);
    nextEdge += node.edges.length;
    expect(d.kind).toBe(node.kind === 'expanded' ? NODE_KIND_EXPANDED : NODE_KIND_TERMINAL);

    const stats: ActionEdge[] = node.edges.map((e) => ({ action: e.action, stats: createEdgeStats(e) }));
    const visitSum = node.kind === 'expanded' ? parentVisitCount(stats) : 0;
    expect(d.visitSum).toBe(visitSum);
    maxVisitSum = Math.max(maxVisitSum, visitSum);
    maxEdgeCount = Math.max(maxEdgeCount, node.edges.length);
    expect(d.flags).toBe(expectedFlags(node.edges));

    // Side tables carry the CPU's own f64 values and the node's identity
    expect(tree.nodeHistory[i]).toEqual(node.history ?? null);
    expect(tree.nodeFen[i]).toBe(node.fen ?? null);
    if (node.history !== undefined) expect(tree.nodeIndexOfHistory.get(node.history.join(' '))).toBe(i);

    node.edges.forEach((edge, local) => {
      const e = d.edges[local]!;
      const slot = d.edgeStart + local;
      // Local order equals the input's edge order, and the key decodes back to the same MoveId
      expect(e.action).toBe(edge.action);
      expect(tree.edgeAction[slot]).toBe(edge.action);
      expect(e.visits).toBe(edge.visits);
      expect(Object.is(e.prior32, Math.fround(edge.prior))).toBe(true);
      expect(Object.is(e.totalValue32, Math.fround(edge.totalValue))).toBe(true);
      expect(tree.edgePrior64[slot]).toBe(edge.prior);
      expect(tree.edgeTotalValue64[slot]).toBe(edge.totalValue);
      // child = NONE exactly when N = 0, and otherwise the child's breadth-first index
      expect(e.child).toBe(edge.child === null ? NONE : indexOf.get(edge.child)!);
      expect(edge.child === null).toBe(edge.visits === 0);
      if (edge.child !== null) {
        const c = decoded[e.child]!;
        expect([c.parentNode, c.parentEdgeLocal, c.depth]).toEqual([i, local, d.depth + 1]);
      }
    });

    // The oracle's view of the node is the CPU's statistics, and it selects exactly as on the original edges
    expect(nodeActionEdges(tree, i)).toEqual(stats);
    if (node.kind === 'expanded') {
      const puct = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };
      expect(selectPuctAction(nodeActionEdges(tree, i), puct)).toEqual(selectPuctAction(stats, puct));
    }
  });
  expect([decoded[0]!.parentNode, decoded[0]!.parentEdgeLocal, decoded[0]!.depth]).toEqual([NONE, NONE, 0]);
  expect(tree.maxVisitSum).toBe(maxVisitSum);
  expect(tree.maxEdgeCount).toBe(maxEdgeCount);
}

describe('SER-2 and SER-3: snapshots of real SerialMcts trees', () => {
  it.each(CASES)('$name', async ({ tree }) => {
    const view = await tree();
    const snapshot = serializeTree(view);
    checkSnapshot(view, snapshot);
    // The root's visit sum is the number of simulations, by CPU invariant I3
    expect(readNodeField(snapshot, 0, NODE.visitSum)).toBe(view.edges.reduce((sum, e) => sum + e.visits, 0));
    // Serialization is deterministic and does not modify its input
    const again = serializeTree(view);
    expect(again.nodeBytes).toEqual(snapshot.nodeBytes);
    expect(again.edgeBytes).toEqual(snapshot.edgeBytes);
  }, 60_000);

  it('contains terminal nodes in the fixtures that have them', async () => {
    const view = await searchTree(ChessState.fromFen(F2_FEN), new UniformEvaluator(), 40, C1);
    const decoded = decodeSnapshot(serializeTree(view).nodeBytes, serializeTree(view).edgeBytes);
    const terminals = decoded.filter((node) => node.kind === NODE_KIND_TERMINAL);
    expect(terminals.length).toBeGreaterThan(0);
    for (const node of terminals) expect([node.edgeCount, node.visitSum]).toEqual([0, 0]);
  });
});

describe('SER-3: synthetic trees and float32 conversion', () => {
  it('stores fround of P and W, exact N, and little-endian words', () => {
    const tree = serializeTree(expanded([edgeOf('e2e4', 0.1, 3, -0.7), edgeOf('d2d4', 0.9)]));
    const decoded = decodeSnapshot(tree.nodeBytes, tree.edgeBytes);
    expect(decoded[0]!.edges.map((e) => [e.action, e.prior32, e.totalValue32, e.visits])).toEqual([
      ['e2e4', Math.fround(0.1), Math.fround(-0.7), 3],
      ['d2d4', Math.fround(0.9), 0, 0],
    ]);
    // Header word 1 (edgeCount = 2) as raw little-endian bytes
    expect([...tree.nodeBytes.subarray(4, 8)]).toEqual([2, 0, 0, 0]);
    expect(tree.nodeCount).toBe(2);
    expect(decoded[1]!.kind).toBe(NODE_KIND_TERMINAL);
  });

  it('accepts a single terminal root, and a node with exactly 4096 edges', () => {
    const lone = serializeTree(terminal());
    expect([lone.nodeCount, lone.edgeCount, lone.maxVisitSum]).toEqual([1, 0, 0]);
    const moves = allStructuralStrings().filter(isCanonical).slice(0, MAX_EDGES_PER_NODE);
    expect(moves).toHaveLength(MAX_EDGES_PER_NODE);
    const wide = serializeTree(expanded(moves.map((m) => edgeOf(m, 1 / MAX_EDGES_PER_NODE))));
    expect(wide.maxEdgeCount).toBe(MAX_EDGES_PER_NODE);
  });

  it('sets SUBNORMAL_PRIOR and PRIOR_F32_COLLISION from the f64 priors', () => {
    const plain = serializeTree(expanded([edgeOf('a2a3', 0.5), edgeOf('b2b3', 0.5)]));
    expect(readNodeField(plain, 0, NODE.flags)).toBe(0);
    const collision = serializeTree(expanded([edgeOf('a2a3', 0.3), edgeOf('b2b3', 0.3 + 1e-12), edgeOf('c2c3', 0.4 - 1e-12)]));
    expect(readNodeField(collision, 0, NODE.flags)).toBe(FLAG_PRIOR_F32_COLLISION);
    const subnormal = serializeTree(expanded([edgeOf('a2a3', 1e-40), edgeOf('b2b3', 1e-50), edgeOf('c2c3', 1)]));
    expect(readNodeField(subnormal, 0, NODE.flags)).toBe(FLAG_SUBNORMAL_PRIOR);
  });

  it('numbers nodes breadth-first across levels', () => {
    const grandchild = expanded([edgeOf('a7a6', 1, 1, 0.5)]);
    const child: TreeInput = { kind: 'expanded', edges: [{ action: 'a2a3' as MoveId, prior: 1, visits: 2, totalValue: 0.5, child: grandchild }] };
    const root = expanded([
      { action: 'e2e4' as MoveId, prior: 0.5, visits: 3, totalValue: 1, child },
      edgeOf('d2d4', 0.5, 1, -1),
    ]);
    const tree = serializeTree(root);
    checkSnapshot(root, tree);
    const decoded = decodeSnapshot(tree.nodeBytes, tree.edgeBytes);
    // Root, then its two children, then the grandchild, then the grandchild's terminal leaf
    expect(decoded.map((n) => n.depth)).toEqual([0, 1, 1, 2, 3]);
    expect(decoded.map((n) => n.edgeStart)).toEqual([0, 2, 3, 3, 4]);
  });
});

describe('SER-4: rejections', () => {
  const ok = () => edgeOf('e2e4', 1);
  const cases: [string, () => TreeInput, Parameters<typeof expectGpuError>[1]][] = [
    ['unknown kind', () => ({ kind: 'leaf', edges: [] }) as unknown as TreeInput, 'invalid-snapshot'],
    ['edges not an array', () => ({ kind: 'expanded', edges: null }) as unknown as TreeInput, 'invalid-snapshot'],
    ['terminal node with edges', () => ({ kind: 'terminal', edges: [ok()] }), 'invalid-snapshot'],
    ['expanded node without edges', () => expanded([]), 'invalid-snapshot'],
    ['more than 4096 edges', () => expanded(Array.from({ length: MAX_EDGES_PER_NODE + 1 }, ok)), 'bound-exceeded'],
    ['edge not an object', () => expanded([null as never]), 'invalid-snapshot'],
    ['prior NaN', () => expanded([edgeOf('e2e4', Number.NaN)]), 'invalid-snapshot'],
    ['prior above 1', () => expanded([edgeOf('e2e4', 1.5)]), 'invalid-snapshot'],
    ['negative prior', () => expanded([edgeOf('e2e4', -0.5), edgeOf('d2d4', 1.5)]), 'invalid-snapshot'],
    ['priors not summing to 1', () => expanded([edgeOf('e2e4', 0.5), edgeOf('d2d4', 0.4)]), 'invalid-snapshot'],
    ['fractional visits', () => expanded([edgeOf('e2e4', 1, 1.5, 0)]), 'invalid-snapshot'],
    ['negative visits', () => expanded([{ action: 'e2e4' as MoveId, prior: 1, visits: -1, totalValue: 0, child: null }]), 'invalid-snapshot'],
    ['|W| above N', () => expanded([edgeOf('e2e4', 1, 2, 2.5)]), 'invalid-snapshot'],
    ['W nonzero with N = 0', () => expanded([{ action: 'e2e4' as MoveId, prior: 1, visits: 0, totalValue: 0.5, child: null }]), 'invalid-snapshot'],
    ['visits above 2^24 − 1', () => expanded([edgeOf('e2e4', 1, MAX_VISITS + 1, 0)]), 'bound-exceeded'],
    ['visit sum above 2^24 − 1', () => expanded([edgeOf('e2e4', 0.5, 2 ** 23, 0), edgeOf('d2d4', 0.5, 2 ** 23, 0)]), 'bound-exceeded'],
    ['visited edge without child', () => expanded([{ action: 'e2e4' as MoveId, prior: 1, visits: 1, totalValue: 0, child: null }]), 'invalid-snapshot'],
    ['unvisited edge with child', () => expanded([{ action: 'e2e4' as MoveId, prior: 1, visits: 0, totalValue: 0, child: terminal() }]), 'invalid-snapshot'],
    ['child not an object', () => expanded([{ action: 'e2e4' as MoveId, prior: 1, visits: 1, totalValue: 0, child: 7 as never }]), 'invalid-snapshot'],
    ['shared subtree', () => {
      const leaf = terminal();
      return expanded([
        { action: 'e2e4' as MoveId, prior: 0.5, visits: 1, totalValue: 0, child: leaf },
        { action: 'd2d4' as MoveId, prior: 0.5, visits: 1, totalValue: 0, child: leaf },
      ]);
    }, 'invalid-snapshot'],
    ['duplicate history', () => ({
      kind: 'expanded', history: [], edges: [{ action: 'e2e4' as MoveId, prior: 1, visits: 1, totalValue: 0, child: { kind: 'terminal', edges: [], history: [] } }],
    }), 'invalid-snapshot'],
    ['duplicate action', () => expanded([edgeOf('e2e4', 0.5), edgeOf('e2e4', 0.5)]), 'move-order'],
    ['same-square move', () => expanded([edgeOf('e2e2', 1)]), 'move-order'],
    ['promotion off the last rank', () => expanded([edgeOf('e2e4q', 1)]), 'move-order'],
    ['uppercase move', () => expanded([edgeOf('E2E4', 1)]), 'move-order'],
    ['root not an object', () => null as unknown as TreeInput, 'invalid-snapshot'],
  ];

  it.each(cases)('%s', (_name, build, code) => {
    expectGpuError(() => serializeTree(build()), code);
  });

  it('rejects a cycle back to the root', () => {
    const root = { kind: 'expanded', edges: [] as unknown[] } as { kind: 'expanded'; edges: unknown[] };
    root.edges.push({ action: 'e2e4', prior: 1, visits: 1, totalValue: 0, child: root });
    expectGpuError(() => serializeTree(root as unknown as TreeInput), 'invalid-snapshot');
  });

  it('keeps the Stage 1 error as the cause', () => {
    const error = expectGpuError(() => serializeTree(expanded([edgeOf('e2e4', 2)])), 'invalid-snapshot');
    expect((error.cause as { name?: string }).name).toBe('SearchError');
  });

  it('rejects out-of-range node indices in the readers', () => {
    const tree = serializeTree(terminal());
    for (const node of [-1, 1, 0.5]) expectGpuError(() => readNodeField(tree, node, NODE.edgeCount), 'invalid-snapshot');
  });
});
