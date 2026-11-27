/**
 * The mutable, GPU-resident tree arena of Milestone 3 Phase A (docs/MILESTONE3_GPU_DESCENT_SPEC.md §3, §6)
 *
 * The CPU search tree is authoritative. TreeMirror keeps a byte-exact encoding of it in the Milestone 2 NodeHeader and EdgeRecord
 * layouts (src/gpu/layout.ts), indexed in allocation order (root = 0), plus the per-edge virtual-loss counts of the current batch.
 * Every value is fround of the CPU f64 value; nothing exists only on the GPU. Changes are tracked as dirty records and coalesced
 * into byte ranges, which GpuTreeArena writes to the GPU buffers at the sync points of §6.
 *
 * Node and edge encoding follows src/gpu/snapshot.ts exactly (field order, NONE, kinds, prior flags, move keys); ARENA-1 checks it
 * against serializeTree. Only node order differs: allocation order here, breadth-first there.
 */

import type { ExpandedNode, SearchNode, TreeEdge } from '../mcts/node.js';
import { GpuDescentError } from './descent-errors.js';
import {
  EDGE,
  EDGE_RECORD_BYTES,
  F32_MIN_NORMAL,
  FLAG_PRIOR_F32_COLLISION,
  FLAG_SUBNORMAL_PRIOR,
  MAX_NODES,
  MAX_VISITS,
  NODE,
  NODE_HEADER_BYTES,
  NODE_KIND_EXPANDED,
  NODE_KIND_TERMINAL,
  NONE,
} from './layout.js';
import { encodeMoveKey } from './move-key.js';

/** Most legal moves of any chess position; used to reserve edge capacity for a batch's new nodes (§3.5) */
export const MAX_LEGAL_MOVES = 218;

/** A half-open range [start, end) of record indices */
export interface RecordRange {
  readonly start: number;
  readonly end: number;
}

export interface DirtyRanges {
  readonly nodes: readonly RecordRange[];
  readonly edges: readonly RecordRange[];
  readonly vl: readonly RecordRange[];
}

const DEFAULT_CAPACITY = Object.freeze({ nodes: 1024, edges: 32 * 1024 });

/** Coalesces a set of indices into sorted, maximal runs */
export function coalesce(indices: Iterable<number>): RecordRange[] {
  const sorted = [...indices].sort((a, b) => a - b);
  const out: RecordRange[] = [];
  for (const i of sorted) {
    const last = out.at(-1);
    if (last !== undefined && last.end === i) out[out.length - 1] = { start: last.start, end: i + 1 };
    else out.push({ start: i, end: i + 1 });
  }
  return out;
}

function subtreeSize(root: SearchNode): { nodes: number; edges: number } {
  let nodes = 0;
  let edges = 0;
  const stack: SearchNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop()!;
    nodes++;
    if (node.kind !== 'expanded') continue;
    edges += node.edges.length;
    for (const edge of node.edges) if (edge.child !== null) stack.push(edge.child);
  }
  return { nodes, edges };
}

export class TreeMirror {
  #nodeBytes: Uint8Array;
  #edgeBytes: Uint8Array;
  #vl: Uint32Array;
  #nodeView: DataView;
  #edgeView: DataView;
  #nodeCount = 0;
  #edgeCount = 0;
  readonly #nodeIndex = new Map<SearchNode, number>();
  readonly #nodes: SearchNode[] = [];
  readonly #edgeSlot = new Map<TreeEdge, number>();
  readonly #edges: TreeEdge[] = [];
  readonly #edgeStart: number[] = [];
  readonly #depth: number[] = [];
  #maxNodeDepth = 0;
  readonly #dirtyNodes = new Set<number>();
  readonly #dirtyEdges = new Set<number>();
  readonly #dirtyVl = new Set<number>();
  #grown = false;

  /** Encodes the tree below root (normally a freshly created root), breadth-first from index 0 */
  constructor(root: SearchNode, capacity: { readonly nodes: number; readonly edges: number } = DEFAULT_CAPACITY) {
    for (const [name, value] of [['nodes', capacity.nodes], ['edges', capacity.edges]] as const) {
      if (!Number.isSafeInteger(value) || value < 1) throw new GpuDescentError('invalid-options', `Initial ${name} capacity must be a positive integer, received ${String(value)}`);
    }
    // The initial capacity always holds the given subtree
    const size = subtreeSize(root);
    const nodeCap = Math.max(capacity.nodes, size.nodes);
    const edgeCap = Math.max(capacity.edges, size.edges, 1);
    this.#nodeBytes = new Uint8Array(nodeCap * NODE_HEADER_BYTES);
    this.#edgeBytes = new Uint8Array(edgeCap * EDGE_RECORD_BYTES);
    this.#vl = new Uint32Array(edgeCap);
    this.#nodeView = new DataView(this.#nodeBytes.buffer);
    this.#edgeView = new DataView(this.#edgeBytes.buffer);
    this.#appendSubtree(root, NONE, NONE, 0);
  }

  get nodeCount(): number {
    return this.#nodeCount;
  }

  get edgeCount(): number {
    return this.#edgeCount;
  }

  get nodeCapacity(): number {
    return this.#nodeBytes.byteLength / NODE_HEADER_BYTES;
  }

  get edgeCapacity(): number {
    return this.#vl.length;
  }

  /** Largest depth of any node (root = 0); a walk has at most maxNodeDepth + 1 edges */
  get maxNodeDepth(): number {
    return this.#maxNodeDepth;
  }

  /** True once since the last takeGrown(): the byte arrays were reallocated, so GPU buffers must be recreated */
  takeGrown(): boolean {
    const grown = this.#grown;
    this.#grown = false;
    return grown;
  }

  nodeIndex(node: SearchNode): number | undefined {
    return this.#nodeIndex.get(node);
  }

  node(index: number): SearchNode | undefined {
    return this.#nodes[index];
  }

  edgeSlot(edge: TreeEdge): number | undefined {
    return this.#edgeSlot.get(edge);
  }

  edge(slot: number): TreeEdge | undefined {
    return this.#edges[slot];
  }

  /** First edge slot of an expanded node */
  edgeStart(index: number): number {
    return this.#edgeStart[index]!;
  }

  /** The encoded node headers, edge records and virtual-loss counts over [0, count) */
  bytes(): { readonly nodes: Uint8Array; readonly edges: Uint8Array; readonly vl: Uint8Array } {
    return {
      nodes: this.#nodeBytes.subarray(0, this.#nodeCount * NODE_HEADER_BYTES),
      edges: this.#edgeBytes.subarray(0, this.#edgeCount * EDGE_RECORD_BYTES),
      vl: new Uint8Array(this.#vl.buffer, 0, this.#edgeCount * 4),
    };
  }

  /** The whole allocated byte arrays, for a full upload after growth */
  allocated(): { readonly nodes: Uint8Array; readonly edges: Uint8Array; readonly vl: Uint8Array } {
    return { nodes: this.#nodeBytes, edges: this.#edgeBytes, vl: new Uint8Array(this.#vl.buffer) };
  }

  virtualLoss(slot: number): number {
    return this.#vl[slot]!;
  }

  /** Sets one edge's virtual-loss count in the mirror */
  setVirtualLoss(slot: number, count: number): void {
    if (!Number.isInteger(slot) || slot < 0 || slot >= this.#edgeCount) throw new GpuDescentError('invalid-options', `Edge slot ${slot} is outside [0, ${this.#edgeCount})`);
    if (!Number.isSafeInteger(count) || count < 0 || count > MAX_VISITS) throw new GpuDescentError('bound-exceeded', `Virtual loss ${count} on slot ${slot} is outside [0, ${MAX_VISITS}]`);
    if (this.#vl[slot] === count) return;
    this.#vl[slot] = count;
    this.#dirtyVl.add(slot);
  }

  /**
   * Reallocates so that extraNodes more nodes and extraEdges more edges fit, doubling capacity as needed
   *
   * @throws GpuDescentError 'capacity-exceeded' when the node count would pass 2^24 or the edge bytes the storage binding limit
   */
  ensureCapacity(extraNodes: number, extraEdges: number, maxBindingBytes: number = Number.MAX_SAFE_INTEGER): void {
    const nodes = this.#nodeCount + extraNodes;
    const edges = this.#edgeCount + extraEdges;
    const edgeLimit = Math.floor(maxBindingBytes / EDGE_RECORD_BYTES);
    const nodeLimit = Math.min(MAX_NODES, Math.floor(maxBindingBytes / NODE_HEADER_BYTES));
    if (nodes > nodeLimit) throw new GpuDescentError('capacity-exceeded', `${nodes} nodes exceed the arena limit of ${nodeLimit}`);
    if (edges > edgeLimit) throw new GpuDescentError('capacity-exceeded', `${edges} edges exceed the arena limit of ${edgeLimit} (storage binding ${maxBindingBytes} bytes)`);
    let nodeCap = this.nodeCapacity;
    let edgeCap = this.edgeCapacity;
    while (nodeCap < nodes) nodeCap = Math.min(nodeLimit, nodeCap * 2);
    while (edgeCap < edges) edgeCap = Math.min(edgeLimit, edgeCap * 2);
    if (nodeCap === this.nodeCapacity && edgeCap === this.edgeCapacity) return;
    const nodeBytes = new Uint8Array(nodeCap * NODE_HEADER_BYTES);
    nodeBytes.set(this.#nodeBytes);
    const edgeBytes = new Uint8Array(edgeCap * EDGE_RECORD_BYTES);
    edgeBytes.set(this.#edgeBytes);
    const vl = new Uint32Array(edgeCap);
    vl.set(this.#vl);
    this.#nodeBytes = nodeBytes;
    this.#edgeBytes = edgeBytes;
    this.#vl = vl;
    this.#nodeView = new DataView(nodeBytes.buffer);
    this.#edgeView = new DataView(edgeBytes.buffer);
    this.#grown = true;
  }

  /**
   * Mirrors a CPU commit of one walk: appends any child the commit created, then re-encodes every edge of the path and every
   * node's visit sum (§6, S3 and S4)
   */
  syncPath(nodes: readonly ExpandedNode[], edges: readonly TreeEdge[]): void {
    edges.forEach((edge, t) => {
      const parent = this.#required(nodes[t]!);
      const slot = this.#slotOf(edge);
      if (edge.child !== null && !this.#nodeIndex.has(edge.child)) {
        this.#appendSubtree(edge.child, parent, slot - this.#edgeStart[parent]!, this.#depth[parent]! + 1);
      }
      this.#encodeEdge(slot);
    });
    for (const node of nodes) this.#encodeVisitSum(this.#required(node));
  }

  /** Dirty record ranges since the last call, then clears them */
  takeDirty(): DirtyRanges {
    const out = { nodes: coalesce(this.#dirtyNodes), edges: coalesce(this.#dirtyEdges), vl: coalesce(this.#dirtyVl) };
    this.#dirtyNodes.clear();
    this.#dirtyEdges.clear();
    this.#dirtyVl.clear();
    return out;
  }

  #required(node: SearchNode): number {
    const index = this.#nodeIndex.get(node);
    if (index === undefined) throw new GpuDescentError('invalid-walk', 'A committed node is not in the arena');
    return index;
  }

  #slotOf(edge: TreeEdge): number {
    const slot = this.#edgeSlot.get(edge);
    if (slot === undefined) throw new GpuDescentError('invalid-walk', `Edge ${edge.action} is not in the arena`);
    return slot;
  }

  // Breadth-first from node, with indices assigned when a node is queued, as serializeTree does
  #appendSubtree(node: SearchNode, parentNode: number, parentEdgeLocal: number, depth: number): void {
    const queue: { node: SearchNode; parentNode: number; parentEdgeLocal: number; depth: number }[] = [{ node, parentNode, parentEdgeLocal, depth }];
    const first = this.#nodeCount;
    this.#claim(node, first);
    for (let q = 0; q < queue.length; q++) {
      const item = queue[q]!;
      const index = first + q;
      const edgeStart = this.#edgeCount;
      let flags = 0;
      if (item.node.kind === 'expanded') {
        const priorByF32 = new Map<number, number>();
        item.node.edges.forEach((edge, local) => {
          const p32 = Math.fround(edge.stats.prior);
          if (edge.stats.prior > 0 && p32 < F32_MIN_NORMAL) flags |= FLAG_SUBNORMAL_PRIOR;
          const earlier = priorByF32.get(p32);
          if (earlier === undefined) priorByF32.set(p32, edge.stats.prior);
          else if (earlier !== edge.stats.prior) flags |= FLAG_PRIOR_F32_COLLISION;
          const slot = this.#edgeCount++;
          if (slot >= this.edgeCapacity) throw new GpuDescentError('capacity-exceeded', `Edge slot ${slot} is beyond the arena capacity ${this.edgeCapacity}`);
          this.#edgeSlot.set(edge, slot);
          this.#edges[slot] = edge;
          if (edge.child !== null) {
            this.#claim(edge.child, first + queue.length);
            queue.push({ node: edge.child, parentNode: index, parentEdgeLocal: local, depth: item.depth + 1 });
          }
        });
      }
      if (index >= this.nodeCapacity) throw new GpuDescentError('capacity-exceeded', `Node ${index} is beyond the arena capacity ${this.nodeCapacity}`);
      this.#nodes[index] = item.node;
      this.#edgeStart[index] = edgeStart;
      this.#depth[index] = item.depth;
      this.#maxNodeDepth = Math.max(this.#maxNodeDepth, item.depth);
      this.#nodeCount = index + 1;
      const count = item.node.kind === 'expanded' ? item.node.edges.length : 0;
      const words = [edgeStart, count, item.node.kind === 'expanded' ? NODE_KIND_EXPANDED : NODE_KIND_TERMINAL, 0, item.parentNode, item.parentEdgeLocal, item.depth, flags];
      words.forEach((w, k) => this.#nodeView.setUint32(index * NODE_HEADER_BYTES + 4 * k, w, true));
      this.#dirtyNodes.add(index);
      for (let slot = edgeStart; slot < edgeStart + count; slot++) this.#encodeEdge(slot);
      this.#encodeVisitSum(index);
    }
  }

  #claim(node: SearchNode, index: number): void {
    if (this.#nodeIndex.has(node)) throw new GpuDescentError('invalid-walk', 'A node appears twice in the tree');
    this.#nodeIndex.set(node, index);
  }

  #encodeEdge(slot: number): void {
    const edge = this.#edges[slot]!;
    const { prior, visits, totalValue } = edge.stats;
    if (visits > MAX_VISITS) throw new GpuDescentError('bound-exceeded', `Edge ${edge.action} has ${visits} visits, above ${MAX_VISITS}`);
    const child = edge.child === null ? NONE : this.#nodeIndex.get(edge.child);
    if (child === undefined) throw new GpuDescentError('invalid-walk', `The child of edge ${edge.action} is not in the arena`);
    const base = slot * EDGE_RECORD_BYTES;
    this.#edgeView.setFloat32(base + EDGE.prior, prior, true);
    this.#edgeView.setFloat32(base + EDGE.totalValue, totalValue, true);
    this.#edgeView.setUint32(base + EDGE.visits, visits, true);
    this.#edgeView.setUint32(base + EDGE.child, child, true);
    this.#edgeView.setUint32(base + EDGE.moveKey, encodeMoveKey(edge.action), true);
    this.#dirtyEdges.add(slot);
  }

  #encodeVisitSum(index: number): void {
    const node = this.#nodes[index]!;
    let sum = 0;
    if (node.kind === 'expanded') for (const edge of node.edges) sum += edge.stats.visits;
    if (sum > MAX_VISITS) throw new GpuDescentError('bound-exceeded', `Node ${index} has visit sum ${sum}, above ${MAX_VISITS}`);
    const at = index * NODE_HEADER_BYTES + 4 * NODE.visitSum;
    if (this.#nodeView.getUint32(at, true) === sum && !this.#dirtyNodes.has(index)) return;
    this.#nodeView.setUint32(at, sum, true);
    this.#dirtyNodes.add(index);
  }
}
