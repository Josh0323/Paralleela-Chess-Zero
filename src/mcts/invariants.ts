/**
 * Independent checker for the documented tree invariants I1–I8 and I13
 *
 * This module is an oracle, not part of the search: production modules never import it
 * It recomputes visit totals, perspective signs, and value sums with its own arithmetic
 * It deliberately calls none of backupPath, applyEdgeBackup, valueForPlayer, selectPuctAction, or parentVisitCount,
 * so a defect in that Stage 1 arithmetic cannot vouch for itself
 * The only Stage 1 function it calls is the validator assertEdgeStats
 */

import type { MoveId } from '../chess/move.js';
import { assertEdgeStats } from '../search/edge.js';
import { MctsError } from './errors.js';
import type { ReadonlyExpandedNode, ReadonlySearchNode, ReadonlyTreeEdge } from './node.js';
import { treeAccess, type SerialMcts } from './serial.js';

/** Largest accepted relative difference in I6, scaled by max(1, N(e)) */
const I6_TOLERANCE = 1e-12;

/**
 * Checks every invariant of a search's tree and throws on the first violation
 *
 * @throws MctsError with code 'invariant-violation', naming the invariant and the path from the root
 */
export function assertTreeInvariants(search: SerialMcts): void {
  const { root, simulations } = treeAccess(search);
  checkTree(root, simulations);
}

/**
 * Checks a node tree directly; assertTreeInvariants is a thin call to this function
 *
 * Not exported from the package, and also used by the checker's own tests on hand-built trees
 *
 * @throws MctsError with code 'invariant-violation'
 */
export function checkTree(root: ReadonlySearchNode, simulations: number): void {
  if (root.kind === 'terminal') {
    checkTerminal(root.state.status().kind, [], 'root');
    fail('I3', [], simulations === 0 ? null : `a terminal root must have 0 simulations, found ${simulations}`);
    return;
  }
  // I3: the root's own evaluation is not a simulation, so its edge visits sum to the simulation count
  const rootTotal = visitTotal(root);
  fail('I3', [], rootTotal === simulations ? null : `Σ N(root,·) = ${rootTotal}, but ${simulations} simulations completed`);
  checkNode(root, []);
  checkEdges(root, [], root.state.startFen);
}

// A node's own invariants are checked before the parent edge's relation to it, so a broken node is reported as the root cause
function checkNode(node: ReadonlyExpandedNode, path: readonly MoveId[]): void {
  // I1: an expanded node is ongoing and has exactly its legal moves as edges, in legalMoveIds() order
  fail('I1', path, node.state.status().kind === 'ongoing' ? null : 'an expanded node must be an ongoing position');
  const legal = node.state.legalMoveIds();
  const actions = node.edges.map((edge) => edge.action);
  fail('I1', path, legal.length > 0 ? null : 'an expanded node must have at least one legal move');
  fail('I1', path, sameSequence(actions, legal) ? null : `edges [${actions.join(' ')}] differ from legalMoveIds() [${legal.join(' ')}]`);
  fail('I1', path, new Set(actions).size === actions.length ? null : 'edges contain a duplicate action');

  // I13: the stored value is w − l for the side to move
  fail('I13', path, node.value.player === node.state.sideToMove ? null : `value is for ${node.value.player}, but ${node.state.sideToMove} is to move`);
  fail('I13', path, node.value.value === node.wdl.w - node.wdl.l ? null : `value ${node.value.value} differs from w − l = ${node.wdl.w - node.wdl.l}`);
}

function checkEdges(node: ReadonlyExpandedNode, path: readonly MoveId[], startFen: string): void {
  for (const edge of node.edges) {
    const edgePath = [...path, edge.action];
    checkEdge(node, edge, edgePath, startFen);
  }
}

function checkEdge(parent: ReadonlyExpandedNode, edge: ReadonlyTreeEdge, path: readonly MoveId[], startFen: string): void {
  // I7: statistics are valid and frozen; prior stability over time is checked by the tests, since no original prior is stored here
  try {
    assertEdgeStats(edge.stats);
  } catch (error) {
    throw new MctsError('invariant-violation', `I7 at ${describePath(path)}: ${error instanceof Error ? error.message : String(error)}`, { cause: error });
  }
  fail('I7', path, Object.isFrozen(edge.stats) ? null : 'edge statistics must be frozen');

  // I2: a child exists exactly when the edge has been visited
  const child = edge.child;
  fail('I2', path, (child === null) === (edge.stats.visits === 0) ? null : `child is ${child === null ? 'null' : 'present'} but N = ${edge.stats.visits}`);
  if (child === null) return;

  // I8: the child's history extends the parent's by exactly this action, from the same start, with the other side to move
  const expected = [...parent.state.history(), edge.action];
  fail('I8', path, sameSequence(child.state.history(), expected) ? null : `history [${child.state.history().join(' ')}] is not [${expected.join(' ')}]`);
  fail('I8', path, child.state.startFen === startFen ? null : `startFen ${child.state.startFen} differs from the root's ${startFen}`);
  fail('I8', path, child.state.sideToMove !== parent.state.sideToMove ? null : 'the side to move does not alternate');

  if (child.kind === 'terminal') {
    checkTerminal(child.state.status().kind, path, 'child');
    const status = child.state.status();
    const exact = status.kind === 'checkmate' ? -1 : 0;
    fail('I5', path, child.terminal.player === child.state.sideToMove && child.terminal.value === exact ? null : `terminal value ${child.terminal.value} for ${child.terminal.player} is not the rules' value ${exact}`);
    // I5: every visit backed up the same exact terminal value, negated for the parent's mover
    const expectedTotal = -edge.stats.visits * child.terminal.value;
    fail('I5', path, edge.stats.totalValue === expectedTotal ? null : `W = ${edge.stats.totalValue}, expected −N · v = ${expectedTotal}`);
    return;
  }

  checkNode(child, path);

  // I4: one visit expanded the child and updated none of its edges, and every later visit went through one of them
  const childTotal = visitTotal(child);
  fail('I4', path, edge.stats.visits === 1 + childTotal ? null : `N = ${edge.stats.visits}, expected 1 + Σ N(child,·) = ${1 + childTotal}`);

  // I6: W(e) = −(v(child) + Σ_b W(child, b)), up to accumulated float64 rounding
  let childValueSum = 0;
  for (const grandchildEdge of child.edges) childValueSum += grandchildEdge.stats.totalValue;
  const expectedTotal = -(child.value.value + childValueSum);
  const tolerance = I6_TOLERANCE * Math.max(1, edge.stats.visits);
  fail('I6', path, Math.abs(edge.stats.totalValue - expectedTotal) <= tolerance ? null : `W = ${edge.stats.totalValue}, expected −(v + Σ W) = ${expectedTotal}`);

  checkEdges(child, path, startFen);
}

function checkTerminal(kind: string, path: readonly MoveId[], what: string): void {
  fail('I1', path, kind !== 'ongoing' ? null : `a terminal ${what} must not be an ongoing position`);
}

function visitTotal(node: ReadonlyExpandedNode): number {
  let total = 0;
  for (const edge of node.edges) total += edge.stats.visits;
  return total;
}

function sameSequence(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((value, i) => value === b[i]);
}

function describePath(path: readonly MoveId[]): string {
  return path.length === 0 ? 'the root' : `path ${path.join(' ')}`;
}

function fail(invariant: string, path: readonly MoveId[], problem: string | null): void {
  if (problem !== null) {
    throw new MctsError('invariant-violation', `${invariant} at ${describePath(path)}: ${problem}`);
  }
}
