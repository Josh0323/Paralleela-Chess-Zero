/**
 * The independent tree checker rejects one deliberate corruption per invariant and accepts the uncorrupted trees
 *
 * Trees are built by hand from real ChessStates and src/search statistics, without running a search,
 * so the checker is tested on its own and no production code exists only for these tests
 * checkTree and the node types are internal, so they are imported by module path rather than from the package
 */

import { describe, expect, it } from 'vitest';

import { ChessState, createEdgeStats, type Wdl } from '../../src/index.js';
import { MctsError } from '../../src/mcts/index.js';
import { checkTree } from '../../src/mcts/invariants.js';
import type { ExpandedNode, SearchNode, TerminalNode, TreeEdge } from '../../src/mcts/node.js';
import { F2_FEN } from '../fixtures/mcts.js';
import { wdlFromValue } from '../helpers/mcts.js';

interface Visited {
  readonly visits: number;
  readonly total: number;
  readonly child: SearchNode;
}

type Mutable<T> = { -readonly [K in keyof T]: T[K] };
type MutableExpanded = Mutable<ExpandedNode> & { edges: TreeEdge[] };

function expanded(state: ChessState, wdl: Wdl, visited: Readonly<Record<string, Visited>> = {}): MutableExpanded {
  const legal = state.legalMoveIds();
  return {
    kind: 'expanded',
    state,
    wdl,
    value: { value: wdl.w - wdl.l, player: state.sideToMove },
    edges: legal.map((action) => {
      const hit = visited[action];
      return {
        action,
        stats: createEdgeStats({ prior: 1 / legal.length, visits: hit?.visits ?? 0, totalValue: hit?.total ?? 0 }),
        child: hit?.child ?? null,
      };
    }),
  };
}

function terminal(state: ChessState): Mutable<TerminalNode> {
  const status = state.status();
  return { kind: 'terminal', state, terminal: { value: status.kind === 'checkmate' ? -1 : 0, player: state.sideToMove } };
}

/** Tree A, the F5 root after e2e4 and e2e4 e7e5: root·e2e4 (2, −0.5), e2e4·e7e5 (1, 0.25), with 2 simulations */
function treeA() {
  const root = ChessState.initial();
  const b = root.play('e2e4');
  const c = b.play('e7e5');
  const nodeC = expanded(c, wdlFromValue(-0.25));
  const nodeB = expanded(b, wdlFromValue(0.25), { e7e5: { visits: 1, total: 0.25, child: nodeC } });
  const rootNode = expanded(root, wdlFromValue(0), { e2e4: { visits: 2, total: -0.5, child: nodeB } });
  return { rootNode, nodeB, nodeC, simulations: 2 };
}

/** Tree B, the F2 root with a mate visited twice and a fifty-move draw visited once, with 3 simulations */
function treeB() {
  const root = ChessState.fromFen(F2_FEN);
  const mate = terminal(root.play('a1a8'));
  const draw = terminal(root.play('a1a2'));
  const rootNode = expanded(root, wdlFromValue(0), {
    a1a8: { visits: 2, total: 2, child: mate },
    a1a2: { visits: 1, total: 0, child: draw },
  });
  return { rootNode, mate, draw, simulations: 3 };
}

const edge = (node: ExpandedNode, action: string): TreeEdge => node.edges.find((e) => e.action === action)!;

function expectViolation(root: SearchNode, simulations: number, invariant: string): void {
  let thrown: unknown;
  try {
    checkTree(root, simulations);
  } catch (error) {
    thrown = error;
  }
  expect(thrown).toBeInstanceOf(MctsError);
  expect((thrown as MctsError).code).toBe('invariant-violation');
  expect((thrown as MctsError).message.startsWith(`${invariant} at `), (thrown as MctsError).message).toBe(true);
}

describe('checkTree accepts consistent trees', () => {
  it('accepts tree A, tree B, and a terminal root with no simulations', () => {
    const a = treeA();
    const b = treeB();
    expect(() => checkTree(a.rootNode, a.simulations)).not.toThrow();
    expect(() => checkTree(b.rootNode, b.simulations)).not.toThrow();
    expect(() => checkTree(terminal(ChessState.fromFen(F2_FEN).play('a1a8')), 0)).not.toThrow();
  });
});

describe('checkTree rejects one corruption per invariant', () => {
  it('I1: edges out of legalMoveIds() order, a missing edge, a duplicate edge, or an expanded or terminal node with the wrong status', () => {
    const reversed = treeA();
    reversed.rootNode.edges.reverse();
    expectViolation(reversed.rootNode, 2, 'I1');

    const missing = treeA();
    missing.rootNode.edges.pop();
    expectViolation(missing.rootNode, 2, 'I1');

    const duplicate = treeA();
    duplicate.rootNode.edges[duplicate.rootNode.edges.length - 1] = { ...duplicate.rootNode.edges[0]! };
    expectViolation(duplicate.rootNode, 2, 'I1');

    const finished = treeB();
    edge(finished.rootNode, 'a1a8').child = expanded(ChessState.fromFen(F2_FEN).play('a1a8'), wdlFromValue(0));
    expectViolation(finished.rootNode, 3, 'I1');

    const ongoing = treeA();
    edge(ongoing.nodeB, 'e7e5').child = terminal(ongoing.nodeC.state);
    expectViolation(ongoing.rootNode, 2, 'I1');
  });

  it('I2: a visited edge without a child, or an unvisited edge with one', () => {
    const orphaned = treeA();
    edge(orphaned.nodeB, 'e7e5').child = null;
    expectViolation(orphaned.rootNode, 2, 'I2');

    const premature = treeA();
    edge(premature.rootNode, 'd2d4').child = expanded(ChessState.initial().play('d2d4'), wdlFromValue(0));
    expectViolation(premature.rootNode, 2, 'I2');
  });

  it('I3: a simulation count that differs from Σ N(root,·), including for a terminal root', () => {
    const a = treeA();
    expectViolation(a.rootNode, 3, 'I3');
    expectViolation(terminal(ChessState.fromFen(F2_FEN).play('a1a8')), 1, 'I3');
  });

  it('I4: an edge count that is not 1 + Σ N(child,·)', () => {
    const a = treeA();
    edge(a.rootNode, 'e2e4').stats = createEdgeStats({ prior: 1 / 20, visits: 3, totalValue: -0.5 });
    // With 3 simulations I3 holds at the root, so I4 at e2e4 is the first violation
    expectViolation(a.rootNode, 3, 'I4');
  });

  it('I5: a terminal edge whose W is not −N · v, or a terminal value that is not the rules’ value', () => {
    const wrongTotal = treeB();
    edge(wrongTotal.rootNode, 'a1a8').stats = createEdgeStats({ prior: 1 / 20, visits: 2, totalValue: 1 });
    expectViolation(wrongTotal.rootNode, 3, 'I5');

    const wrongValue = treeB();
    wrongValue.mate.terminal = { value: 0, player: 'b' };
    expectViolation(wrongValue.rootNode, 3, 'I5');
  });

  it('I6: an expanded edge whose W is not −(v + Σ W(child,·))', () => {
    const a = treeA();
    edge(a.rootNode, 'e2e4').stats = createEdgeStats({ prior: 1 / 20, visits: 2, totalValue: -0.25 });
    expectViolation(a.rootNode, 2, 'I6');
  });

  it('I7: statistics that fail Stage 1 validation or are not frozen', () => {
    const invalid = treeA();
    edge(invalid.rootNode, 'a2a3').stats = { prior: 1.5, visits: 0, totalValue: 0 };
    expectViolation(invalid.rootNode, 2, 'I7');

    const unfrozen = treeA();
    edge(unfrozen.rootNode, 'a2a3').stats = { prior: 1 / 20, visits: 0, totalValue: 0 };
    expectViolation(unfrozen.rootNode, 2, 'I7');
  });

  it('I8: a child whose history does not extend the parent by the edge action', () => {
    const fromFen = treeA();
    edge(fromFen.rootNode, 'e2e4').child = { ...fromFen.nodeB, state: ChessState.fromFen(fromFen.nodeB.state.fen()) };
    expectViolation(fromFen.rootNode, 2, 'I8');

    const wrongMove = treeA();
    const d2d4 = expanded(ChessState.initial().play('d2d4'), wdlFromValue(0.25), {});
    edge(wrongMove.rootNode, 'e2e4').child = { ...d2d4, edges: wrongMove.nodeB.edges };
    expectViolation(wrongMove.rootNode, 2, 'I8');
  });

  it('I13: a stored value that is not w − l for the side to move', () => {
    const wrongValue = treeA();
    wrongValue.nodeB.value = { value: 0.5, player: 'b' };
    expectViolation(wrongValue.rootNode, 2, 'I13');

    const wrongPlayer = treeA();
    wrongPlayer.nodeB.value = { value: 0.25, player: 'w' };
    expectViolation(wrongPlayer.rootNode, 2, 'I13');
  });
});
