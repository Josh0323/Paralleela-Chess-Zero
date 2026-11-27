/**
 * ARENA-1–3 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.1): the CPU byte mirror of the Phase A tree arena
 *
 * Trees are grown here with the same CPU building blocks the searches use (expandedNode, terminalNode, readEvaluations, backupPath),
 * and the mirror is synced after every commit exactly as GpuBatchedMcts does. Its bytes are decoded with the Milestone 2
 * independent decoder and compared with serializeTree of the same tree, after mapping allocation order to breadth-first order.
 */

import { describe, expect, it } from 'vitest';

import { backupPath, createRng, type ChessState } from '../../src/index.js';
import { TreeMirror, coalesce } from '../../src/gpu/arena.js';
import { GpuDescentError } from '../../src/gpu/descent-errors.js';
import { EDGE_RECORD_BYTES, MAX_NODES, MAX_VISITS, NODE_HEADER_BYTES, NONE } from '../../src/gpu/layout.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { readEvaluations } from '../../src/mcts/evaluation.js';
import { expandedNode, prepareNode, terminalNode, type ExpandedNode, type SearchNode, type TreeEdge } from '../../src/mcts/node.js';
import { describe as describeNode } from '../../src/mcts/report.js';
import { DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { decodeSnapshot } from '../helpers/gpu.js';
import { syntheticEvaluator } from '../helpers/timing-evaluator.js';

const historyOf = (node: SearchNode) => node.state.history().join(' ');

/** ARENA-1: the mirror decodes to the same tree as serializeTree, node order mapped through the history keys */
export function expectMirrorMatchesTree(mirror: TreeMirror, root: SearchNode): void {
  const snap = serializeTree(describeNode(root));
  expect(mirror.nodeCount).toBe(snap.nodeCount);
  expect(mirror.edgeCount).toBe(snap.edgeCount);
  const bytes = mirror.bytes();
  const ours = decodeSnapshot(bytes.nodes, bytes.edges);
  const theirs = decodeSnapshot(snap.nodeBytes, snap.edgeBytes);
  const toBfs = (i: number) => (i === NONE ? NONE : snap.nodeIndexOfHistory.get(historyOf(mirror.node(i)!))!);
  ours.forEach((node, i) => {
    const j = toBfs(i);
    expect(j, `arena node ${i} has no serializeTree counterpart`).toBeTypeOf('number');
    const other = theirs[j]!;
    expect({ ...node, edgeStart: 0, parentNode: toBfs(node.parentNode), edges: node.edges.map((e) => ({ ...e, child: toBfs(e.child) })) }).toEqual({
      ...other,
      edgeStart: 0,
      edges: other.edges,
    });
    // Allocation order: edges of a node are contiguous and start where the mirror says
    expect(node.edgeStart).toBe(mirror.edgeStart(i));
  });
}

interface Grown {
  readonly root: ExpandedNode;
  readonly mirror: TreeMirror;
}

/** One simulation with random descent, committed and mirrored the way GpuBatchedMcts commits a walk */
async function simulate(root: ExpandedNode, mirror: TreeMirror, rng: () => number): Promise<{ nodes: ExpandedNode[]; edges: TreeEdge[] }> {
  const nodes: ExpandedNode[] = [];
  const edges: TreeEdge[] = [];
  let node: ExpandedNode = root;
  for (;;) {
    const edge = node.edges[Math.floor(rng() * node.edges.length)]!;
    nodes.push(node);
    edges.push(edge);
    if (edge.child === null || edge.child.kind === 'terminal') break;
    node = edge.child;
  }
  const last = edges.at(-1)!;
  let leaf: SearchNode | null = null;
  let value;
  if (last.child !== null && last.child.kind === 'terminal') {
    value = last.child.terminal;
  } else {
    const state: ChessState = nodes.at(-1)!.state.play(last.action);
    const status = state.status();
    if (status.kind !== 'ongoing') {
      const t = terminalNode(state, status);
      leaf = t;
      value = t.terminal;
    } else {
      const [evaluation] = await readEvaluations([state], syntheticEvaluator());
      const e = expandedNode(state, evaluation!);
      leaf = e;
      value = e.value;
    }
  }
  const updated = backupPath(edges.map((edge, t) => ({ stats: edge.stats, player: nodes[t]!.state.sideToMove })), value);
  edges.forEach((edge, t) => (edge.stats = updated[t]!));
  if (leaf !== null) last.child = leaf;
  mirror.syncPath(nodes, edges);
  return { nodes, edges };
}

async function grow(state: ChessState, simulations: number, seed: number, capacity?: { nodes: number; edges: number }): Promise<Grown> {
  const root = (await prepareNode(state, syntheticEvaluator())) as ExpandedNode;
  const mirror = new TreeMirror(root, capacity);
  const rng = createRng(seed);
  for (let i = 0; i < simulations; i++) await simulate(root, mirror, rng);
  return { root, mirror };
}

describe('ARENA-1 the mirror encodes the CPU tree exactly', () => {
  it.each(DESCENT_ROOTS)('after every commit of a random 300-simulation search (%s)', async (_, state) => {
    const root = (await prepareNode(state, syntheticEvaluator())) as ExpandedNode;
    const mirror = new TreeMirror(root);
    expectMirrorMatchesTree(mirror, root);
    const rng = createRng(17);
    for (let i = 0; i < 300; i++) {
      await simulate(root, mirror, rng);
      if (i % 25 === 0 || i === 299) expectMirrorMatchesTree(mirror, root);
    }
  });

  it('a mirror built from an existing tree equals the incrementally synced mirror', async () => {
    const { root, mirror } = await grow(DESCENT_ROOTS[1]![1], 200, 5);
    const fresh = new TreeMirror(root);
    expectMirrorMatchesTree(fresh, root);
    expectMirrorMatchesTree(mirror, root);
  });

  it('encodes a terminal root as one terminal node with no edges', async () => {
    const mate = DESCENT_ROOTS[3]![1].play('d8h4');
    const root = await prepareNode(mate, syntheticEvaluator());
    const mirror = new TreeMirror(root);
    expect(mirror.nodeCount).toBe(1);
    expect(mirror.edgeCount).toBe(0);
    const [node] = decodeSnapshot(mirror.bytes().nodes, mirror.bytes().edges);
    expect(node!.kind).toBe(1);
    expect(node!.edgeCount).toBe(0);
  });
});

describe('ARENA-2 bounds and capacity', () => {
  it('rejects malformed initial capacities', async () => {
    const root = await prepareNode(DESCENT_ROOTS[0]![1], syntheticEvaluator());
    for (const capacity of [{ nodes: 0, edges: 10 }, { nodes: 10, edges: 1.5 }, { nodes: -1, edges: 1 }]) {
      expect(() => new TreeMirror(root, capacity)).toThrow(expect.objectContaining({ code: 'invalid-options' }));
    }
  });

  it('grows by doubling, preserves every byte, and reports the growth once', async () => {
    const { root, mirror } = await grow(DESCENT_ROOTS[0]![1], 0, 1, { nodes: 1, edges: 1 });
    expect(mirror.takeGrown()).toBe(false);
    const before = mirror.allocated();
    const copy = { nodes: before.nodes.slice(), edges: before.edges.slice() };
    mirror.ensureCapacity(5, 300);
    expect(mirror.takeGrown()).toBe(true);
    expect(mirror.takeGrown()).toBe(false);
    expect(mirror.nodeCapacity).toBeGreaterThanOrEqual(6);
    expect(mirror.edgeCapacity).toBeGreaterThanOrEqual(320);
    expect(mirror.allocated().nodes.subarray(0, copy.nodes.byteLength)).toEqual(copy.nodes);
    expect(mirror.allocated().edges.subarray(0, copy.edges.byteLength)).toEqual(copy.edges);
    // Further simulations after growth still match
    const rng = createRng(3);
    for (let i = 0; i < 5; i++) await simulate(root, mirror, rng);
    expectMirrorMatchesTree(mirror, root);
  });

  it('refuses capacity beyond the node limit or the binding size, without changing anything', async () => {
    const { mirror } = await grow(DESCENT_ROOTS[0]![1], 3, 1);
    const bytes = mirror.allocated().nodes.slice();
    const check = (action: () => void) => {
      let caught: unknown;
      try {
        action();
      } catch (error) {
        caught = error;
      }
      expect(caught).toBeInstanceOf(GpuDescentError);
      expect((caught as GpuDescentError).code).toBe('capacity-exceeded');
    };
    check(() => mirror.ensureCapacity(MAX_NODES, 0));
    check(() => mirror.ensureCapacity(0, 10, (mirror.edgeCount + 5) * EDGE_RECORD_BYTES));
    check(() => mirror.ensureCapacity(10, 0, 5 * NODE_HEADER_BYTES));
    expect(mirror.allocated().nodes).toEqual(bytes);
    expect(mirror.takeGrown()).toBe(false);
  });

  it('bounds virtual-loss counts and slots', async () => {
    const { mirror } = await grow(DESCENT_ROOTS[0]![1], 1, 1);
    expect(() => mirror.setVirtualLoss(mirror.edgeCount, 1)).toThrow(expect.objectContaining({ code: 'invalid-options' }));
    expect(() => mirror.setVirtualLoss(0, MAX_VISITS + 1)).toThrow(expect.objectContaining({ code: 'bound-exceeded' }));
    expect(() => mirror.setVirtualLoss(0, -1)).toThrow(expect.objectContaining({ code: 'bound-exceeded' }));
    mirror.takeDirty();
    mirror.setVirtualLoss(3, 2);
    mirror.setVirtualLoss(3, 2);
    expect(mirror.virtualLoss(3)).toBe(2);
    expect(mirror.takeDirty().vl).toEqual([{ start: 3, end: 4 }]);
  });
});

describe('ARENA-3 dirty ranges cover exactly the changed records', () => {
  it('coalesces indices into maximal sorted runs', () => {
    expect(coalesce([5, 1, 2, 3, 9, 10, 7])).toEqual([
      { start: 1, end: 4 },
      { start: 5, end: 6 },
      { start: 7, end: 8 },
      { start: 9, end: 11 },
    ]);
    expect(coalesce([])).toEqual([]);
  });

  it.each(DESCENT_ROOTS)('for every commit of a random search (%s)', async (_, state) => {
    const root = (await prepareNode(state, syntheticEvaluator())) as ExpandedNode;
    const mirror = new TreeMirror(root);
    mirror.takeDirty();
    const rng = createRng(29);
    for (let i = 0; i < 120; i++) {
      const before = { nodes: mirror.bytes().nodes.slice(), edges: mirror.bytes().edges.slice() };
      await simulate(root, mirror, rng);
      const after = mirror.bytes();
      const changed = (old: Uint8Array, now: Uint8Array, size: number) => {
        const out: number[] = [];
        for (let r = 0; r < now.byteLength / size; r++) {
          const a = now.subarray(r * size, (r + 1) * size);
          const b = old.subarray(r * size, (r + 1) * size);
          if (b.byteLength < size || a.some((x, k) => x !== b[k])) out.push(r);
        }
        return out;
      };
      const dirty = mirror.takeDirty();
      expect(dirty.nodes).toEqual(coalesce(changed(before.nodes, after.nodes, NODE_HEADER_BYTES)));
      expect(dirty.edges).toEqual(coalesce(changed(before.edges, after.edges, EDGE_RECORD_BYTES)));
      expect(dirty.vl).toEqual([]);
    }
  });
});
