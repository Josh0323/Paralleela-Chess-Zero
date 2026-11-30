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
import { BUFFER_USAGE, MAP_MODE_READ, type GpuBufferLike, type GpuDeviceLike } from '../../src/gpu/device.js';
import { GpuBatchedMcts, gpuBatchedTreeAccess, type GpuBatchedMctsTestHooks } from '../../src/gpu/gpu-batched.js';
import { BatchedMcts, type BatchTrace } from '../../src/mcts/batched.js';
import { checkTree } from '../../src/mcts/invariants.js';
import type { TreeView } from '../../src/mcts/report.js';
import { recordingEvaluator, type DescentConfig, type RecordingEvaluator } from '../helpers/descent-workloads.js';
import { buildSelectionTables, type SelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, type GpuSelectionTables } from '../../src/gpu/upload.js';
import type { ExpandedNode, TreeEdge } from '../../src/mcts/node.js';
import { mutantSource, type DescentMutant } from '../helpers/descent-mutants.js';
import { DescentStats, checkRound, type RoundCheck } from '../helpers/descent-reference.js';
import { sha256Hex } from '../helpers/mcts-profile.js';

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
  prefix: Uint32Array = new Uint32Array(0),
): Promise<CheckedRound> {
  const pathCapacity = want * (setup.mirror.maxNodeDepth + 1);
  const round = await descender.round(setup.arena, setup.tables, { want, maxDepth: 256, pathCapacity, diagnostics, prefix });
  const check = checkRound({ root: setup.root, virtual, options, tables: setup.selection, mirror: setup.mirror, round, prefix });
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

// ---- Whole searches (G14–G16) ----

export interface SearchRun {
  readonly traces: readonly BatchTrace[];
  readonly calls: readonly (readonly string[])[];
  readonly view: TreeView;
  /** describe() after every batch, when requested (G14); empty otherwise, to bound memory */
  readonly views: readonly TreeView[];
  readonly simulations: number;
}

export async function runCpuSearch(config: DescentConfig, evaluator: RecordingEvaluator = recordingEvaluator(), perBatchViews = false): Promise<SearchRun> {
  const search = await BatchedMcts.create(config.root, evaluator, { puct: config.puct, batchSize: config.batchSize });
  const traces: BatchTrace[] = [];
  const views: TreeView[] = [];
  while (search.simulations < config.nodes) {
    traces.push(await search.runBatch(config.nodes - search.simulations));
    if (perBatchViews) views.push(search.describe());
  }
  return { traces, calls: evaluator.calls, view: search.describe(), views, simulations: search.simulations };
}

export interface GpuSearchRun extends SearchRun {
  readonly search: GpuBatchedMcts;
  readonly stats: DescentStats;
  /** Every step of every accepted walk took the oracle's edge (§8.3) */
  readonly strict: boolean;
  readonly divergentAcceptedSteps: number;
  readonly divergentDiscardedSteps: number;
  /** SHA-256 over every round's status, records and paths, for the determinism check */
  readonly digest: string;
  /** Position of each truncating record in its round: first, middle or last */
  readonly truncationPositions: { first: number; middle: number; last: number };
  /** Batches that needed more than 1 + (terminal events) + (ambiguity resolutions) rounds (§17.4); must be empty */
  readonly roundBoundViolations: readonly string[];
  /** AMBIGUOUS stops in rounds dispatched with virtual losses present (§17.8 G17 (d)) */
  readonly ambiguityWithVirtualLoss: number;
}

export async function runGpuSearch(
  device: GpuDeviceLike,
  config: DescentConfig,
  extra: GpuBatchedMctsTestHooks = {},
  evaluator: RecordingEvaluator = recordingEvaluator(),
  perBatchViews = false,
): Promise<GpuSearchRun> {
  const stats = new DescentStats();
  const hashed: string[] = [];
  let strict = true;
  let divergentAcceptedSteps = 0;
  let divergentDiscardedSteps = 0;
  let ambiguityWithVirtualLoss = 0;
  const truncationPositions = { first: 0, middle: 0, last: 0 };
  const search = await GpuBatchedMcts.create(config.root, evaluator, { puct: config.puct, batchSize: config.batchSize }, { device }, {
    ...extra,
    afterRound: async (info, round) => {
      const check = checkRound({ root: info.root, virtual: info.virtual, options: info.options, tables: info.selection, mirror: info.mirror, round, prefix: info.prefix });
      stats.add(check, round, config.key);
      if (round.status.code === 3 && (info.virtual.size > 0 || round.records.length > 0)) ambiguityWithVirtualLoss++;
      strict &&= check.strict;
      divergentAcceptedSteps += check.steps.filter((s) => !s.agrees).length - check.divergentDiscardedSteps;
      divergentDiscardedSteps += check.divergentDiscardedSteps;
      const at = check.newTerminalRecord;
      if (at !== null && round.records.length > 1) truncationPositions[at === 0 ? 'first' : at === round.records.length - 1 ? 'last' : 'middle']++;
      const s = round.status;
      hashed.push(JSON.stringify([s.code, s.walksProduced, s.failNode, s.failDetail, round.records, [...round.paths.subarray(0, round.records.reduce((m, r) => Math.max(m, r.pathStart + r.pathLength), s.code === 1 ? s.failNode + s.failDetail : 0))]]));
      await extra.afterRound?.(info, round);
    },
  });
  try {
    const traces: BatchTrace[] = [];
    const views: TreeView[] = [];
    const roundBoundViolations: string[] = [];
    while (search.simulations < config.nodes) {
      const before = search.protocolCounts;
      traces.push(await search.runBatch(config.nodes - search.simulations));
      const after = search.protocolCounts;
      const rounds = after.rounds - before.rounds;
      // Revision 1 (§17.4): at most 1 + terminal events + ambiguity resolutions rounds per batch
      const events =
        after.terminalChildStops - before.terminalChildStops + (after.newTerminalTruncations - before.newTerminalTruncations) + (after.ambiguityResolutions - before.ambiguityResolutions);
      if (rounds > 1 + events) roundBoundViolations.push(`batch ${traces.length}: ${rounds} rounds for ${events} terminal and ambiguity events`);
      if (perBatchViews) views.push(search.describe());
      const { root, simulations } = gpuBatchedTreeAccess(search);
      checkTree(root, simulations);
    }
    return { traces, calls: evaluator.calls, view: search.describe(), views, simulations: search.simulations, search, stats, strict, divergentAcceptedSteps, divergentDiscardedSteps, digest: await sha256Hex(hashed.join('|')), truncationPositions, roundBoundViolations, ambiguityWithVirtualLoss };
  } finally {
    search.dispose();
  }
}

export async function readBuffer(device: GpuDeviceLike, buffer: GpuBufferLike, size: number): Promise<Uint8Array> {
  const staging = device.createBuffer({ size: Math.max(4, size), usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, label: 'pcz-test-readback' });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(MAP_MODE_READ, 0, Math.max(4, size));
    const bytes = new Uint8Array(staging.getMappedRange(0, Math.max(4, size)).slice(0, size));
    staging.unmap();
    return bytes;
  } finally {
    staging.destroy();
  }
}
