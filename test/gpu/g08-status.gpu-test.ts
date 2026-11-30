/**
 * G8: status codes 1–5, with valid neighbours unaffected
 *
 * Codes 1 and 2 come from real requests (indices past the snapshot, terminal nodes of the F2 and F4 trees)
 * Codes 3–5 are unreachable through the serializer, so raw test snapshots patch serialized bytes:
 *   3 EMPTY_NODE: an expanded header with edgeCount 0
 *   4 VISIT_SUM_MISMATCH: a header whose visitSum is one too large
 *   5 TABLE_RANGE: a snapshot that understates maxVisitSum, so the host accepts tables shorter than the node's n
 */

import { describe, expect, it } from 'vitest';

import { ChessState, type PuctOptions } from '../../src/index.js';
import { UniformEvaluator } from '../helpers/uniform-evaluator.js';
import { NODE, NODE_KIND_TERMINAL, NONE } from '../../src/gpu/layout.js';
import { SELECT_STATUS } from '../../src/gpu/select.wgsl.js';
import { readNodeField, serializeTree, type IndexedTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, uploadSnapshot, type SnapshotBytes } from '../../src/gpu/upload.js';
import { C1, F2_FEN, F4_FEN } from '../fixtures/mcts.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { edgeOf, expanded, searchTree } from '../helpers/gpu.js';
import { ADAPTER, compareRun, expandedNodes, expectNoFailures, run, useGpu } from './harness.js';

const gpu = useGpu();
const OPTIONS: PuctOptions = { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 };

function patched(tree: IndexedTree, node: number, word: number, value: number, overrides: Partial<SnapshotBytes> = {}): SnapshotBytes {
  const nodeBytes = tree.nodeBytes.slice();
  new DataView(nodeBytes.buffer).setUint32(node * 32 + word * 4, value, true);
  return { ...tree, nodeBytes, ...overrides };
}

async function selectRaw(bytes: SnapshotBytes, tableLength: number, nodes: number[]) {
  const { device, selector } = gpu.ctx();
  const snapshot = await uploadSnapshot(device, bytes);
  const tables = await uploadSelectionTables(device, buildSelectionTables(OPTIONS, tableLength));
  try {
    return (await selector.select(snapshot, tables, nodes)).results;
  } finally {
    snapshot.destroy();
    tables.destroy();
  }
}

describe(`G8 status codes on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('INVALID_NODE and TERMINAL_NODE on real trees, with every valid request in the batch still matching the oracle', async () => {
    for (const fen of [F2_FEN, F4_FEN]) {
      const tree = serializeTree(await searchTree(ChessState.fromFen(fen), new UniformEvaluator(), 60, C1));
      const terminals = [...Array(tree.nodeCount).keys()].filter((i) => readNodeField(tree, i, NODE.kind) === NODE_KIND_TERMINAL);
      expect(terminals.length).toBeGreaterThan(0);
      const nodes = [...expandedNodes(tree), ...terminals, tree.nodeCount, tree.nodeCount + 7, NONE].sort(() => 0);
      const mixed = nodes.flatMap((n, i) => (i % 3 === 0 ? [NONE, n] : [n]));
      const result = await run(gpu.ctx(), tree, OPTIONS, { nodes: mixed });
      const stats = new EquivalenceStats();
      compareRun(tree, result, stats);
      expectNoFailures(stats, fen);
      result.batch.results.forEach((r, i) => {
        const node = mixed[i]!;
        if (node >= tree.nodeCount) expect(r).toEqual({ status: SELECT_STATUS.INVALID_NODE, localIndex: NONE, edgeSlot: NONE, child: NONE, parentVisits: 0, moveKey: NONE });
        else if (terminals.includes(node)) expect(r.status).toBe(SELECT_STATUS.TERMINAL_NODE);
      });
    }
  });

  it('EMPTY_NODE, VISIT_SUM_MISMATCH and TABLE_RANGE from raw snapshots, beside unaffected valid requests', async () => {
    // Two independent expanded nodes under one root, so one can be corrupted while the other stays valid
    const tree = serializeTree(
      expanded([
        { action: 'e2e4' as never, prior: 0.5, visits: 6, totalValue: 1, child: expanded([edgeOf('e7e5', 0.6, 3, 1), edgeOf('d7d5', 0.4, 2, -1)]) },
        { action: 'd2d4' as never, prior: 0.5, visits: 1, totalValue: 0, child: expanded([edgeOf('d7d5', 1)]) },
      ]),
    );
    // Node 1 has n = 5; node 2 has n = 0; the root has n = 7
    expect([1, 2, 0].map((n) => readNodeField(tree, n, NODE.visitSum))).toEqual([5, 0, 7]);
    const valid = await selectRaw(tree, 8, [0, 1, 2]);
    expect(valid.map((r) => r.status)).toEqual([0, 0, 0]);

    const empty = await selectRaw(patched(tree, 1, NODE.edgeCount, 0), 8, [1, 0, 2]);
    expect(empty.map((r) => r.status)).toEqual([SELECT_STATUS.EMPTY_NODE, 0, 0]);
    expect([empty[1], empty[2]]).toEqual([valid[0], valid[2]]);

    const mismatch = await selectRaw(patched(tree, 1, NODE.visitSum, 6), 8, [1, 0, 2]);
    expect(mismatch.map((r) => r.status)).toEqual([SELECT_STATUS.VISIT_SUM_MISMATCH, 0, 0]);
    expect(mismatch[0]!.parentVisits).toBe(5);
    expect([mismatch[1], mismatch[2]]).toEqual([valid[0], valid[2]]);

    // maxVisitSum understated as 4: the host accepts tables of length 5, the GPU finds n = 5 (node 1) and n = 7 (root) out of range
    const range = await selectRaw({ ...tree, maxVisitSum: 4 }, 5, [1, 0, 2]);
    expect(range.map((r) => r.status)).toEqual([SELECT_STATUS.TABLE_RANGE, SELECT_STATUS.TABLE_RANGE, 0]);
    expect(range[2]).toEqual(valid[2]);
  });
});
