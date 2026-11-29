/**
 * The particle search tree and its flat integer encoding (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §2, §7)
 *
 * Nodes hold a running mean v (from their own side to move, B1) and a real-valued count M (Eq. 9). Node indices follow allocation
 * order with the root at 0; each node's edges occupy contiguous slots in legalMoveIds() order. The flat encoding is exactly what the
 * selectors read: per-node headers, per-slot child indices and per-slot thresholds, all u32
 */

import type { MoveId } from '../chess/move.js';
import type { ChessState } from '../chess/state.js';
import { KIND_EXPANDED, KIND_TERMINAL, MAX_EDGES_PER_NODE, NO_CHILD } from './config.js';
import { PmctsError } from './errors.js';

export interface PmctsNode {
  readonly index: number;
  readonly state: ChessState;
  readonly kind: 'expanded' | 'terminal';
  readonly parent: PmctsNode | null;
  /** Edge index of this node in its parent, −1 for the root */
  readonly parentEdge: number;
  /** v_φ(s) for an evaluated node, the exact value for a terminal one; from the side to move at s */
  readonly rawValue: number;
  readonly actions: readonly MoveId[];
  readonly priors: readonly number[];
  /** First edge slot in the flat encoding */
  readonly edgeStart: number;
  readonly children: (PmctsNode | null)[];
  /** Running mean of returns, Eq. 9 */
  v: number;
  /** M(s), Eq. 9; 1 at creation (p. 6) */
  M: number;
}

/** u32 words per node header: edgeStart, edgeCount, kind, reserved */
export const NODE_WORDS = 4;

/** Flat, preallocated encoding of the tree for the selectors (§7) */
export class FlatTree {
  readonly nodeCapacity: number;
  readonly edgeCapacity: number;
  readonly nodes: Uint32Array;
  readonly child: Uint32Array;
  readonly thresh: Uint32Array;
  #nodeCount = 0;
  #edgeCount = 0;
  #dirty = new Set<number>();

  constructor(nodeCapacity: number) {
    if (!Number.isSafeInteger(nodeCapacity) || nodeCapacity < 1) throw new PmctsError('invalid-options', `Bad node capacity ${nodeCapacity}`);
    this.nodeCapacity = nodeCapacity;
    this.edgeCapacity = nodeCapacity * MAX_EDGES_PER_NODE;
    this.nodes = new Uint32Array(nodeCapacity * NODE_WORDS);
    this.child = new Uint32Array(this.edgeCapacity).fill(NO_CHILD);
    this.thresh = new Uint32Array(this.edgeCapacity);
  }

  get nodeCount(): number {
    return this.#nodeCount;
  }

  get edgeCount(): number {
    return this.#edgeCount;
  }

  /** Appends a node header; returns its index and first edge slot */
  addNode(kind: 'expanded' | 'terminal', edgeCount: number): { index: number; edgeStart: number } {
    if (this.#nodeCount >= this.nodeCapacity) throw new PmctsError('budget-exhausted', `The tree is full (${this.nodeCapacity} nodes)`);
    if (edgeCount > MAX_EDGES_PER_NODE || (kind === 'expanded') !== edgeCount > 0) {
      throw new PmctsError('invariant-violation', `A ${kind} node cannot have ${edgeCount} edges`);
    }
    const index = this.#nodeCount++;
    const edgeStart = this.#edgeCount;
    this.#edgeCount += edgeCount;
    const base = index * NODE_WORDS;
    this.nodes[base] = edgeStart;
    this.nodes[base + 1] = edgeCount;
    this.nodes[base + 2] = kind === 'expanded' ? KIND_EXPANDED : KIND_TERMINAL;
    this.nodes[base + 3] = 0;
    this.#dirty.add(index);
    return { index, edgeStart };
  }

  setChild(parent: PmctsNode, edge: number, childIndex: number): void {
    this.child[parent.edgeStart + edge] = childIndex;
    this.#dirty.add(parent.index);
  }

  setThresholds(node: PmctsNode, thresholds: Uint32Array): void {
    if (thresholds.length !== node.actions.length) throw new PmctsError('invariant-violation', 'Threshold count differs from edge count');
    this.thresh.set(thresholds, node.edgeStart);
    this.#dirty.add(node.index);
  }

  /** Marks nodes dirty again, for a selection that failed before it could use them */
  restoreDirty(nodes: readonly number[]): void {
    for (const n of nodes) this.#dirty.add(n);
  }

  /** Node indices whose header, child slots or thresholds changed since the last call, ascending */
  takeDirty(): number[] {
    const out = [...this.#dirty].sort((a, b) => a - b);
    this.#dirty = new Set();
    return out;
  }
}
