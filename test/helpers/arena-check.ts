/**
 * ARENA-1 check (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.1): the mirror decodes, with the Milestone 2 independent decoder, to the same
 * tree as serializeTree of the CPU tree, after mapping allocation order to breadth-first order through the history keys
 */

import { expect } from 'vitest';

import type { TreeMirror } from '../../src/gpu/arena.js';
import { NONE } from '../../src/gpu/layout.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import type { SearchNode } from '../../src/mcts/node.js';
import { describe as describeNode } from '../../src/mcts/report.js';
import { decodeSnapshot } from './gpu.js';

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
