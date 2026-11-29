/**
 * Encapsulation of the live tree and the source-level separation of production traversal from the checker
 *
 * The invariant checker reads the tree through treeAccess, which must hand out a frozen copy, never live nodes
 * The I12 and §17 criterion 4 source checks are automated here, so a regression fails the suite instead of waiting for a manual grep
 */

import { describe, expect, it } from 'vitest';

import { ChessState } from '../../src/index.js';
import { SerialMcts, assertTreeInvariants } from '../../src/mcts/index.js';
import type { ReadonlySearchNode } from '../../src/mcts/node.js';
import { treeAccess } from '../../src/mcts/serial.js';
import { C1, F5_TABLE } from '../fixtures/mcts.js';
import { pathOf, runChecked, scriptedEvaluator, simulateChecked } from '../helpers/mcts.js';

function everyNodeAndEdge(node: ReadonlySearchNode, visit: (value: object) => void): void {
  visit(node);
  if (node.kind === 'terminal') return;
  visit(node.edges);
  for (const edge of node.edges) {
    visit(edge);
    if (edge.child !== null) everyNodeAndEdge(edge.child, visit);
  }
}

describe('treeAccess', () => {
  it('returns a deep-frozen copy whose nodes and edges are not the live ones, sharing only immutable statistics', async () => {
    const search = await SerialMcts.create(ChessState.initial(), scriptedEvaluator(F5_TABLE), C1);
    await runChecked(search, 3);
    const first = treeAccess(search);
    const second = treeAccess(search);

    expect(Object.isFrozen(first)).toBe(true);
    expect(first.simulations).toBe(3);
    everyNodeAndEdge(first.root, (value) => expect(Object.isFrozen(value)).toBe(true));

    // Each call copies the expanded nodes and edges afresh, while the frozen Stage 1 statistics are the same objects
    expect(first.root).not.toBe(second.root);
    if (first.root.kind !== 'expanded' || second.root.kind !== 'expanded') throw new Error('expected an expanded root');
    expect(first.root.edges[0]).not.toBe(second.root.edges[0]);
    expect(first.root.edges[0]!.stats).toBe(second.root.edges[0]!.stats);
    expect(Object.isFrozen(first.root.edges[0]!.stats)).toBe(true);
  });

  it('cannot be used to change the search', async () => {
    const search = await SerialMcts.create(ChessState.initial(), scriptedEvaluator(F5_TABLE), C1);
    await runChecked(search, 3);
    const before = search.describe();
    const { root } = treeAccess(search);
    if (root.kind !== 'expanded') throw new Error('expected an expanded root');
    const d2d4 = root.edges.find((edge) => edge.action === 'd2d4')!;

    expect(() => {
      (d2d4 as { child: unknown }).child = null;
    }).toThrow(TypeError);
    expect(() => {
      (d2d4 as { stats: unknown }).stats = { prior: 0.25, visits: 0, totalValue: 0 };
    }).toThrow(TypeError);
    expect(() => {
      (root.edges as unknown as unknown[]).pop();
    }).toThrow(TypeError);

    expect(search.describe()).toEqual(before);
    assertTreeInvariants(search);
    expect(pathOf(await simulateChecked(search))).toBe('d2d4 d7d5 c2c4');
  });
});

// The test tsconfig has no Node typings by design, so the one Node API needed here is typed locally
interface FileSystem {
  readFileSync(path: URL, encoding: 'utf8'): string;
}
const { readFileSync } = (await import('node:' + 'fs')) as FileSystem;

describe('source separation of traversal and checker (I12, §17 criterion 4)', () => {
  const read = (name: string) => readFileSync(new URL(`../../src/mcts/${name}`, import.meta.url), 'utf8');
  // Comments may discuss the forbidden operations, so only code is scanned
  const code = (name: string) =>
    read(name)
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/\/\/.*$/gm, '');
  // The production modules of §10.1; index.ts is the public barrel and re-exports assertTreeInvariants by design
  const production = ['errors.ts', 'evaluation.ts', 'node.ts', 'serial.ts', 'batched.ts', 'report.ts', 'search.ts'];

  it('production modules contain no PUCT, logarithm, randomness, clock, or visit-increment arithmetic', () => {
    for (const name of production) {
      const source = code(name);
      for (const forbidden of [/Math\.(sqrt|log|log1p|random)\b/, /Date\.now/, /\bperformance\b/, /visits\s*\+\s*1/, /visits\s*\+\+/]) {
        expect(forbidden.test(source), `${name} matches ${forbidden}`).toBe(false);
      }
    }
  });

  it('production modules never import the checker, and import neither chess.js nor the engine stubs', () => {
    for (const name of production) {
      const imports = [...code(name).matchAll(/from\s+'([^']+)'/g)].map((match) => match[1]);
      expect(imports.filter((path) => /invariants|chess\.js$|^chess\.js|stubs/.test(path!)), name).toEqual([]);
    }
  });

  it('the only value subtraction in production code is w − l in wdlValue', () => {
    expect(code('evaluation.ts')).toContain('return wdl.w - wdl.l;');
    for (const name of production) {
      // Subtractions of value-like operands; index arithmetic and the WDL sum tolerance are not value subtractions
      const hits = [...code(name).matchAll(/(\w[\w.]*)\s+-\s+(\w[\w.]*)/g)].map((match) => match[0]);
      const values = hits.filter((hit) => !/length - 1|sum - 1|wdl\.w - wdl\.l|nodes - mcts\.simulations/.test(hit));
      expect(values, name).toEqual([]);
    }
  });

  it('the adapter reaches the core only through SerialMcts, BatchedMcts, MctsError, and report types, and imports no Stage 1 module (§14.1)', () => {
    const imports = [...code('search.ts').matchAll(/from\s+'([^']+)'/g)].map((match) => match[1]);
    expect(imports.sort()).toEqual(['../chess/move.js', '../chess/state.js', '../engine/contract.js', './batched.js', './errors.js', './report.js', './serial.js']);
    // report.js contributes types only, so no report function is reimplemented or bypassed
    expect(code('search.ts')).toMatch(/import type \{ RootEdgeStatistics \} from '\.\/report\.js'/);
    expect(code('search.ts')).toMatch(/import type \{ Evaluator, RootChild, Search, SearchParams, SearchResult, Wdl \} from '\.\.\/engine\/contract\.js'/);
  });

  it('the checker uses no Stage 1 arithmetic, and the traversal calls every Stage 1 function it must reuse', () => {
    const checker = code('invariants.ts');
    for (const name of ['backupPath', 'applyEdgeBackup', 'valueForPlayer', 'selectPuctAction', 'parentVisitCount']) {
      expect(new RegExp(`\\b${name}\\b`).test(checker), `invariants.ts uses ${name}`).toBe(false);
    }
    const traversal = production.map(code).join('\n');
    for (const name of ['selectPuctAction', 'backupPath', 'terminalValue', 'initialEdgeStats', 'validatePriorDistribution']) {
      expect(new RegExp(`\\b${name}\\(`).test(traversal), `no production call to ${name}`).toBe(true);
    }
  });
});
