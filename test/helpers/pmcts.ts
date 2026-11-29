/**
 * Test helpers for the Phase B particle search (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §9, §12)
 */

import type { MoveId } from '../../src/chess/move.js';
import {
  FlatTree,
  NO_CHILD,
  THRESHOLD_RESOLUTION,
  type PmctsNode,
  END_LEAF,
  END_TERMINAL,
  NODE_WORDS,
  ParticleMcts,
  type ParticleSelector,
  type SelectionRequest,
  type SelectionResult,
} from '../../src/pmcts/index.js';

/** Edge slots of a move path from the root of a search, and how the path ends */
export function pathSlots(search: ParticleMcts, moves: readonly string[]): { slots: number[]; end: number } {
  const view = search.describe();
  let node = 0;
  const slots: number[] = [];
  let end = -1;
  moves.forEach((move, t) => {
    const legal = search.stateOfNode(node).legalMoveIds();
    const edge = legal.indexOf(move as MoveId);
    if (edge < 0) throw new Error(`${move} is not legal at node ${node}`);
    slots.push(search.flat.nodes[node * NODE_WORDS]! + edge);
    const child = view[node]!.children[edge]!;
    const last = t === moves.length - 1;
    if (last) end = child === -1 ? END_LEAF : view[child]!.kind === 'terminal' ? END_TERMINAL : -1;
    else if (child === -1) throw new Error(`Path ${moves.join(' ')} leaves the tree at ${move}`);
    else node = child;
  });
  if (end < 0) throw new Error(`Path ${moves.join(' ')} does not end at a leaf or terminal child`);
  return { slots, end };
}

/** A selector that returns the move paths set before each iteration, for hand-computed fixtures */
export class ScriptedSelector implements ParticleSelector {
  readonly name = 'scripted';
  search: ParticleMcts | null = null;
  next: readonly (readonly string[])[] = [];
  requests: SelectionRequest[] = [];

  async select(request: SelectionRequest): Promise<SelectionResult> {
    this.requests.push(request);
    if (this.search === null) throw new Error('ScriptedSelector.search is not set');
    const { particles: n, maxDepth: d } = request;
    if (this.next.length !== n) throw new Error(`Scripted ${this.next.length} paths for ${n} particles`);
    const paths = new Uint32Array(n * d);
    const lengths = new Uint32Array(n);
    const ends = new Uint32Array(n);
    this.next.forEach((moves, p) => {
      const { slots, end } = pathSlots(this.search!, moves);
      paths.set(slots, p * d);
      lengths[p] = slots.length;
      ends[p] = end;
    });
    return { paths, lengths, ends };
  }
}

/** A chain of `length` single-edge nodes whose last edge has no child */
export function chainTree(length: number): FlatTree {
  const flat = new FlatTree(length + 1);
  const nodes: PmctsNode[] = [];
  for (let k = 0; k < length; k++) {
    const { index, edgeStart } = flat.addNode('expanded', 1);
    const node = { index, edgeStart, actions: ['a1a2'], children: [null] } as unknown as PmctsNode;
    nodes.push(node);
    flat.setThresholds(node, new Uint32Array([THRESHOLD_RESOLUTION]));
    if (k > 0) flat.setChild(nodes[k - 1]!, 0, index);
  }
  if (flat.child[length - 1] !== NO_CHILD) throw new Error('chain end has a child');
  return flat;
}
