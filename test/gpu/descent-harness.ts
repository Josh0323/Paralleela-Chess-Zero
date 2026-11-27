/**
 * Shared helpers of the Phase A GPU tests G12–G16 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.2)
 *
 * Device acquisition is Milestone 2's harness (useGpu); nothing in it changes. Rounds always run the real kernel through
 * GpuDescender, or a named mutant of it through the same host path.
 */

import { expect } from 'vitest';

import type { PuctOptions } from '../../src/index.js';
import { GpuTreeArena, TreeMirror } from '../../src/gpu/arena.js';
import { GpuDescender, type DescentRound } from '../../src/gpu/descend.js';
import type { GpuDeviceLike } from '../../src/gpu/device.js';
import { buildSelectionTables, type SelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, type GpuSelectionTables } from '../../src/gpu/upload.js';
import type { ExpandedNode, TreeEdge } from '../../src/mcts/node.js';
import { mutantSource, type DescentMutant } from '../helpers/descent-mutants.js';
import { checkRound, type RoundCheck } from '../helpers/descent-reference.js';

export interface ArenaSetup {
  readonly root: ExpandedNode;
  readonly mirror: TreeMirror;
  readonly arena: GpuTreeArena;
  readonly selection: SelectionTables;
  readonly tables: GpuSelectionTables;
  destroy(): void;
}

/** Mirrors and uploads a tree, with tables long enough for want more virtual losses at the root */
export async function arenaFor(device: GpuDeviceLike, root: ExpandedNode, options: PuctOptions, want: number): Promise<ArenaSetup> {
  const mirror = new TreeMirror(root);
  const arena = await GpuTreeArena.create(device, mirror);
  const rootVisits = root.edges.reduce((s, e) => s + e.stats.visits, 0);
  const selection = buildSelectionTables(options, rootVisits + want + 1);
  const tables = await uploadSelectionTables(device, selection);
  return {
    root,
    mirror,
    arena,
    selection,
    tables,
    destroy() {
      arena.destroy();
      tables.destroy();
    },
  };
}

/** Sets the arena's virtual losses to the given map (GPU and mirror) */
export async function setVirtual(setup: ArenaSetup, virtual: ReadonlyMap<TreeEdge, number>): Promise<void> {
  for (let slot = 0; slot < setup.mirror.edgeCount; slot++) setup.mirror.setVirtualLoss(slot, 0);
  for (const [edge, k] of virtual) setup.mirror.setVirtualLoss(setup.mirror.edgeSlot(edge)!, k);
  await setup.arena.flush();
}

export interface CheckedRound {
  readonly round: DescentRound;
  readonly check: RoundCheck;
  /** The GPU virtual-loss buffer after the round equals the checker's expected map */
  readonly vlMatches: boolean;
}

/** One real round from the arena's current state, checked against the oracle, with the vl buffer read back */
export async function checkedRound(
  descender: GpuDescender,
  setup: ArenaSetup,
  options: PuctOptions,
  want: number,
  virtual: ReadonlyMap<TreeEdge, number> = new Map(),
  diagnostics = true,
): Promise<CheckedRound> {
  const pathCapacity = want * (setup.mirror.maxNodeDepth + 1);
  const round = await descender.round(setup.arena, setup.tables, { want, maxDepth: 256, pathCapacity, diagnostics });
  const check = checkRound({ root: setup.root, virtual, options, tables: setup.selection, mirror: setup.mirror, round });
  const back = await setup.arena.readBack();
  const vl = new Uint32Array(back.vl.buffer, back.vl.byteOffset, back.vl.byteLength / 4);
  let vlMatches = true;
  for (let slot = 0; slot < setup.mirror.edgeCount; slot++) {
    if (vl[slot] !== (check.expectedVirtual.get(setup.mirror.edge(slot)!) ?? 0)) vlMatches = false;
  }
  return { round, check, vlMatches };
}

export async function mutantDescender(device: GpuDeviceLike, name: DescentMutant): Promise<GpuDescender> {
  return GpuDescender.create(device, { kernelSource: mutantSource(name) });
}

/** A mutant run fails when any check fails, the vl buffer disagrees, or the host rejects the round */
export function mutantFailed(result: CheckedRound | Error): boolean {
  return result instanceof Error || result.check.failures.length > 0 || !result.vlMatches;
}

export function expectClean(result: CheckedRound, label: string): void {
  expect(result.check.failures, label).toEqual([]);
  expect(result.vlMatches, `${label}: vl buffer`).toBe(true);
}
