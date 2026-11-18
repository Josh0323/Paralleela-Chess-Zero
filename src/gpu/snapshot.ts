/**
 * Serializes a search tree into the GPU-resident indexed layout (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3)
 *
 * The input is any tree of the TreeInput shape; SerialMcts.describe() returns one, so the CPU search is read but never changed
 * Nodes are numbered breadth-first from the root, and each node's edges are contiguous in the input's edge order
 * For a SerialMcts tree that order is legalMoveIds(), so a local edge index means what Stage 1's PuctSelection.index means
 *
 * Every invariant is checked with the Stage 1 validators the CPU search uses, so a snapshot exists only for a tree the CPU could search
 * The f64 statistics are kept beside the f32 bytes, so the oracle always sees the CPU's own values
 */

import { compareMoveIds, type MoveId } from '../chess/move.js';
import { createEdgeStats, type EdgeStats } from '../search/edge.js';
import { validatePriorDistribution } from '../search/priors.js';
import { parentVisitCount, type ActionEdge } from '../search/select.js';
import { GpuSelectionError } from './errors.js';
import {
  EDGE,
  EDGE_RECORD_BYTES,
  F32_MIN_NORMAL,
  FLAG_PRIOR_F32_COLLISION,
  FLAG_SUBNORMAL_PRIOR,
  MAX_EDGES_PER_NODE,
  MAX_NODES,
  MAX_VISITS,
  NODE,
  NODE_HEADER_BYTES,
  NODE_KIND_EXPANDED,
  NODE_KIND_TERMINAL,
  NONE,
} from './layout.js';
import { encodeMoveKey } from './move-key.js';

/** One edge of a tree to serialize; TreeViewEdge has this shape */
export interface EdgeInput {
  readonly action: MoveId;
  readonly prior: number;
  readonly visits: number;
  readonly totalValue: number;
  readonly child: TreeInput | null;
}

/** One node of a tree to serialize; TreeView has this shape, and synthetic test trees may omit history and fen */
export interface TreeInput {
  readonly kind: 'expanded' | 'terminal';
  readonly edges: readonly EdgeInput[];
  readonly history?: readonly MoveId[];
  readonly fen?: string;
}

/** A serialized tree: the bytes to upload, plus CPU-only side tables */
export interface IndexedTree {
  readonly nodeCount: number;
  readonly edgeCount: number;
  /** nodeCount × NodeHeader, little-endian; never modify it, since the upload copies these bytes */
  readonly nodeBytes: Uint8Array;
  /** edgeCount × EdgeRecord, little-endian; never modify it */
  readonly edgeBytes: Uint8Array;
  /** Largest visitSum of any node; the lookup tables need length maxVisitSum + 1 */
  readonly maxVisitSum: number;
  /** Largest edgeCount of any node */
  readonly maxEdgeCount: number;
  /** Per node: history and FEN when the input carried them, else null */
  readonly nodeHistory: readonly (readonly MoveId[] | null)[];
  readonly nodeFen: readonly (string | null)[];
  /** Per edge slot: the MoveId and the original f64 statistics */
  readonly edgeAction: readonly MoveId[];
  readonly edgePrior64: Float64Array;
  readonly edgeTotalValue64: Float64Array;
  readonly edgeVisits: Uint32Array;
  /** Node index of a history key (moves joined by single spaces); defined only for inputs that carry history */
  readonly nodeIndexOfHistory: ReadonlyMap<string, number>;
}

interface Pending {
  readonly input: TreeInput;
  readonly parentNode: number;
  readonly parentEdgeLocal: number;
  readonly depth: number;
}

/**
 * Serializes a tree rooted at root
 *
 * @throws GpuSelectionError with code 'invalid-snapshot', 'move-order', or 'bound-exceeded' (§3.6); Stage 0 and Stage 1 errors are attached as the cause
 */
export function serializeTree(root: TreeInput): IndexedTree {
  const seen = new Set<object>();
  const queue: Pending[] = [{ input: root, parentNode: NONE, parentEdgeLocal: NONE, depth: 0 }];
  claim(seen, root, 'root');

  const headers: number[] = [];
  const edgeAction: MoveId[] = [];
  const prior64: number[] = [];
  const total64: number[] = [];
  const visits: number[] = [];
  const keys: number[] = [];
  const childIndex: number[] = [];
  const nodeHistory: (readonly MoveId[] | null)[] = [];
  const nodeFen: (string | null)[] = [];
  const nodeIndexOfHistory = new Map<string, number>();
  let maxVisitSum = 0;
  let maxEdgeCount = 0;

  // FIFO processing in push order, with indices assigned at push time, gives breadth-first numbering
  for (let index = 0; index < queue.length; index++) {
    const { input, parentNode, parentEdgeLocal, depth } = queue[index]!;
    const where = `node ${index}`;
    if (input.kind !== 'expanded' && input.kind !== 'terminal') {
      throw new GpuSelectionError('invalid-snapshot', `${where}: kind must be 'expanded' or 'terminal', received ${String(input.kind)}`);
    }
    if (!Array.isArray(input.edges)) {
      throw new GpuSelectionError('invalid-snapshot', `${where}: edges must be an array`);
    }
    const edges = input.edges;
    if (input.kind === 'terminal' && edges.length !== 0) {
      throw new GpuSelectionError('invalid-snapshot', `${where}: a terminal node must have no edges, found ${edges.length}`);
    }
    if (input.kind === 'expanded' && edges.length === 0) {
      throw new GpuSelectionError('invalid-snapshot', `${where}: an expanded node must have at least one edge`);
    }
    if (edges.length > MAX_EDGES_PER_NODE) {
      throw new GpuSelectionError('bound-exceeded', `${where}: ${edges.length} edges exceed the bound ${MAX_EDGES_PER_NODE}`);
    }

    const edgeStart = edgeAction.length;
    const actionEdges: ActionEdge[] = [];
    const nodeKeys = new Set<number>();
    const priorByF32 = new Map<number, number>();
    let flags = 0;
    edges.forEach((edge, local) => {
      const at = `${where} edge ${local}`;
      if (typeof edge !== 'object' || edge === null) {
        throw new GpuSelectionError('invalid-snapshot', `${at}: edge must be an object`);
      }
      const key = encodeMoveKey(edge.action);
      if (nodeKeys.has(key)) {
        throw new GpuSelectionError('move-order', `${at}: duplicate action ${edge.action}`);
      }
      nodeKeys.add(key);
      const stats = edgeStats(edge, at);
      if (stats.visits > MAX_VISITS) {
        throw new GpuSelectionError('bound-exceeded', `${at}: ${stats.visits} visits exceed the bound ${MAX_VISITS}`);
      }
      // CPU invariant I2: a child exists exactly when the edge has been visited
      if ((edge.child === null) !== (stats.visits === 0)) {
        throw new GpuSelectionError(
          'invalid-snapshot',
          `${at}: child must be null exactly when visits is 0, but visits is ${stats.visits} and child is ${edge.child === null ? 'null' : 'present'}`,
        );
      }
      let child = NONE;
      if (edge.child !== null) {
        if (typeof edge.child !== 'object') {
          throw new GpuSelectionError('invalid-snapshot', `${at}: child must be a node object or null`);
        }
        claim(seen, edge.child, at);
        child = queue.length;
        if (child >= MAX_NODES) {
          throw new GpuSelectionError('bound-exceeded', `The tree has more than ${MAX_NODES} nodes`);
        }
        queue.push({ input: edge.child, parentNode: index, parentEdgeLocal: local, depth: depth + 1 });
      }

      const p32 = Math.fround(stats.prior);
      if (stats.prior > 0 && p32 < F32_MIN_NORMAL) flags |= FLAG_SUBNORMAL_PRIOR;
      const earlier = priorByF32.get(p32);
      if (earlier === undefined) priorByF32.set(p32, stats.prior);
      else if (earlier !== stats.prior) flags |= FLAG_PRIOR_F32_COLLISION;

      actionEdges.push({ action: edge.action, stats });
      edgeAction.push(edge.action);
      prior64.push(stats.prior);
      total64.push(stats.totalValue);
      visits.push(stats.visits);
      keys.push(key);
      childIndex.push(child);
    });

    let visitSum = 0;
    if (input.kind === 'expanded') {
      checkMoveOrder(actionEdges, keys.slice(edgeStart), where);
      try {
        validatePriorDistribution(actionEdges.map((edge) => edge.stats.prior));
        visitSum = parentVisitCount(actionEdges);
      } catch (error) {
        throw new GpuSelectionError('invalid-snapshot', `${where}: ${(error as Error).message}`, { cause: error });
      }
      if (visitSum > MAX_VISITS) {
        throw new GpuSelectionError('bound-exceeded', `${where}: visit sum ${visitSum} exceeds the bound ${MAX_VISITS}`);
      }
    }
    maxVisitSum = Math.max(maxVisitSum, visitSum);
    maxEdgeCount = Math.max(maxEdgeCount, edges.length);

    headers.push(
      edgeStart,
      edges.length,
      input.kind === 'expanded' ? NODE_KIND_EXPANDED : NODE_KIND_TERMINAL,
      visitSum,
      parentNode,
      parentEdgeLocal,
      depth,
      flags,
    );

    const history = Array.isArray(input.history) ? Object.freeze([...input.history]) : null;
    nodeHistory.push(history);
    nodeFen.push(typeof input.fen === 'string' ? input.fen : null);
    if (history !== null) {
      const historyKey = history.join(' ');
      if (nodeIndexOfHistory.has(historyKey)) {
        throw new GpuSelectionError('invalid-snapshot', `${where}: history "${historyKey}" also belongs to node ${nodeIndexOfHistory.get(historyKey)}`);
      }
      nodeIndexOfHistory.set(historyKey, index);
    }
  }

  const nodeCount = queue.length;
  const edgeCount = edgeAction.length;
  const nodeBytes = new Uint8Array(nodeCount * NODE_HEADER_BYTES);
  const nodeView = new DataView(nodeBytes.buffer);
  headers.forEach((word, i) => nodeView.setUint32(i * 4, word, true));

  const edgeBytes = new Uint8Array(edgeCount * EDGE_RECORD_BYTES);
  const edgeView = new DataView(edgeBytes.buffer);
  for (let slot = 0; slot < edgeCount; slot++) {
    const base = slot * EDGE_RECORD_BYTES;
    edgeView.setFloat32(base + EDGE.prior, prior64[slot]!, true);
    edgeView.setFloat32(base + EDGE.totalValue, total64[slot]!, true);
    edgeView.setUint32(base + EDGE.visits, visits[slot]!, true);
    edgeView.setUint32(base + EDGE.child, childIndex[slot]!, true);
    edgeView.setUint32(base + EDGE.moveKey, keys[slot]!, true);
  }

  return Object.freeze({
    nodeCount,
    edgeCount,
    nodeBytes,
    edgeBytes,
    maxVisitSum,
    maxEdgeCount,
    nodeHistory: Object.freeze(nodeHistory),
    nodeFen: Object.freeze(nodeFen),
    edgeAction: Object.freeze(edgeAction),
    edgePrior64: Float64Array.from(prior64),
    edgeTotalValue64: Float64Array.from(total64),
    edgeVisits: Uint32Array.from(visits),
    nodeIndexOfHistory,
  });
}

/** Reads one u32 field of a node header, for example readNodeField(tree, i, NODE.visitSum) */
export function readNodeField(tree: IndexedTree, node: number, wordOffset: number): number {
  if (!Number.isInteger(node) || node < 0 || node >= tree.nodeCount) {
    throw new GpuSelectionError('invalid-snapshot', `Node ${String(node)} is outside [0, ${tree.nodeCount})`);
  }
  return new DataView(tree.nodeBytes.buffer, tree.nodeBytes.byteOffset).getUint32(node * NODE_HEADER_BYTES + wordOffset * 4, true);
}

/**
 * The node's edges with their original f64 statistics, in local order: exactly what the CPU oracle passes to selectPuctAction
 *
 * A terminal node returns an empty array, for which selectPuctAction throws 'empty-action-set', as the CPU does
 */
export function nodeActionEdges(tree: IndexedTree, node: number): readonly ActionEdge[] {
  const start = readNodeField(tree, node, NODE.edgeStart);
  const count = readNodeField(tree, node, NODE.edgeCount);
  const edges: ActionEdge[] = [];
  for (let slot = start; slot < start + count; slot++) {
    edges.push(
      Object.freeze({
        action: tree.edgeAction[slot]!,
        stats: createEdgeStats({ prior: tree.edgePrior64[slot]!, visits: tree.edgeVisits[slot]!, totalValue: tree.edgeTotalValue64[slot]! }),
      }),
    );
  }
  return Object.freeze(edges);
}

function edgeStats(edge: EdgeInput, at: string): EdgeStats {
  try {
    return createEdgeStats({ prior: edge.prior, visits: edge.visits, totalValue: edge.totalValue });
  } catch (error) {
    throw new GpuSelectionError('invalid-snapshot', `${at}: ${(error as Error).message}`, { cause: error });
  }
}

/** Guard 3 of §3.4: sorting by compareMoveIds must give strictly increasing keys */
function checkMoveOrder(edges: readonly ActionEdge[], keys: readonly number[], where: string): void {
  const order = edges.map((_, i) => i).sort((a, b) => compareMoveIds(edges[a]!.action, edges[b]!.action));
  for (let i = 1; i < order.length; i++) {
    const before = order[i - 1]!;
    const after = order[i]!;
    if (!(keys[before]! < keys[after]!)) {
      throw new GpuSelectionError(
        'move-order',
        `${where}: keys ${keys[before]} (${edges[before]!.action}) and ${keys[after]} (${edges[after]!.action}) do not follow compareMoveIds order`,
      );
    }
  }
}

function claim(seen: Set<object>, node: unknown, at: string): void {
  if (typeof node !== 'object' || node === null) {
    throw new GpuSelectionError('invalid-snapshot', `${at}: node must be an object`);
  }
  if (seen.has(node)) {
    throw new GpuSelectionError('invalid-snapshot', `${at}: a subtree appears more than once, so the input is not a tree`);
  }
  seen.add(node);
}
