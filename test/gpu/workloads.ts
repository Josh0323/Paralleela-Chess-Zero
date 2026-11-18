/**
 * Fixed workloads shared by G10 (determinism) and G11 (error bounds): G1 fixtures, G4 visit totals under every schedule,
 * F1–F6 trees at budget 100, the 218-move position, and two wide synthetic nodes
 */

import { ChessState, PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';
import { MAX_TABLE_LENGTH } from '../../src/gpu/layout.js';
import { serializeTree, type IndexedTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables, type SelectionTables } from '../../src/gpu/tables.js';
import { edgeOf, expanded, hashEvaluator, searchTree } from '../helpers/gpu.js';
import { G1_FIXTURES } from '../helpers/gpu-select-fixtures.js';
import { MAX_MOVES_FEN, QUERY_OPTIONS, SCHEDULES, VISIT_TOTALS, fixtureTrees, nodeWithVisits, wideNode } from './trees.js';
import { tablesFor } from './harness.js';

export interface Workload {
  readonly name: string;
  readonly tree: IndexedTree;
  readonly options: PuctOptions;
  readonly tables: SelectionTables;
}

const TABLE1: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

export async function workloads(): Promise<Workload[]> {
  const out: Workload[] = [];
  for (const f of G1_FIXTURES) {
    const tree = serializeTree(expanded(f.edges.map(([a, p, n, w]) => edgeOf(a, p, n, w))));
    out.push({ name: `G1 ${f.name}`, tree, options: f.options, tables: tablesFor(tree, f.options) });
  }
  for (const [name, options] of SCHEDULES) {
    for (const n of VISIT_TOTALS) {
      const tree = nodeWithVisits(n);
      out.push({ name: `G4 ${name}, n = ${n}`, tree, options, tables: buildSelectionTables(options, n < 1024 ? 1024 : MAX_TABLE_LENGTH) });
    }
  }
  for (const { name, tree } of await fixtureTrees([100])) {
    for (const [optionsName, options] of QUERY_OPTIONS) out.push({ name: `G5 ${name} / ${optionsName}`, tree, options, tables: tablesFor(tree, options) });
  }
  const wide = serializeTree(await searchTree(ChessState.fromFen(MAX_MOVES_FEN), hashEvaluator(218), 300, { puct: TABLE1 }));
  out.push({ name: 'G7 218-move position', tree: wide, options: TABLE1, tables: tablesFor(wide, TABLE1) });
  for (const [width, byQ] of [[600, false], [600, true]] as const) {
    const tree = wideNode(width, 256, byQ);
    out.push({ name: `G7 width ${width}, by Q ${byQ}`, tree, options: TABLE1, tables: tablesFor(tree, TABLE1) });
  }
  return out;
}
