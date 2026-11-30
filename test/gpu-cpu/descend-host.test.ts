/**
 * HOST-2, descender and arena part (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.1): the host side of one round, on the recording mock
 *
 * The mock runs test/helpers/descend-model.ts in place of the kernel. These tests check buffers, bindings, sync and failure
 * handling of GpuDescender and GpuTreeArena. They make no claim about the real kernel (G12–G16 do).
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';
import { ARENA_USAGE, GpuTreeArena, TreeMirror } from '../../src/gpu/arena.js';
import { BUFFER_USAGE } from '../../src/gpu/device.js';
import { GpuDescender, checkDescentLimits, decodeStatus } from '../../src/gpu/descend.js';
import { DESCEND_BINDINGS, DESCEND_STATUS, DESCEND_WORKGROUP_MEMORY_BYTES } from '../../src/gpu/descend.wgsl.js';
import { GpuDescentError } from '../../src/gpu/descent-errors.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables } from '../../src/gpu/upload.js';
import { descendModelDispatch } from '../helpers/descend-model.js';
import { checkRound, referenceRound } from '../helpers/descent-reference.js';
import type { TreeEdge } from '../../src/mcts/node.js';
import { grownTree } from '../helpers/descent-trees.js';
import { DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { DEFAULT_LIMITS, MockDevice } from '../helpers/mock-gpu.js';

const PUCT: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

async function expectDescentError(promise: Promise<unknown> | (() => unknown), code: string): Promise<GpuDescentError> {
  let caught: unknown;
  try {
    await (typeof promise === 'function' ? promise() : promise);
  } catch (error) {
    caught = error;
  }
  expect(caught).toBeInstanceOf(GpuDescentError);
  expect((caught as GpuDescentError).code).toBe(code);
  return caught as GpuDescentError;
}

async function setup(simulations = 60, want = 16) {
  const device = new MockDevice();
  device.onDispatch = (context) => descendModelDispatch(context);
  const root = await grownTree(DESCENT_ROOTS[1]![1], PUCT, simulations);
  const mirror = new TreeMirror(root);
  const arena = await GpuTreeArena.create(device.asDevice(), mirror);
  const rootVisits = root.edges.reduce((s, e) => s + e.stats.visits, 0);
  const selection = buildSelectionTables(PUCT, rootVisits + want + 1);
  const tables = await uploadSelectionTables(device.asDevice(), selection);
  const descender = await GpuDescender.create(device.asDevice());
  const pathCapacity = want * (mirror.maxNodeDepth + 1);
  return { device, root, mirror, arena, selection, tables, descender, pathCapacity };
}

describe('HOST-2 GpuDescender', () => {
  it('requires the descent kernel limits, naming the first one that is too small', () => {
    expect(() => checkDescentLimits(DEFAULT_LIMITS)).not.toThrow();
    for (const [name, value] of [
      ['maxStorageBuffersPerShaderStage', 7],
      ['maxBindingsPerBindGroup', 8],
      ['maxComputeWorkgroupStorageSize', DESCEND_WORKGROUP_MEMORY_BYTES - 1],
      ['maxComputeInvocationsPerWorkgroup', 128],
    ] as const) {
      expect(() => checkDescentLimits({ ...DEFAULT_LIMITS, [name]: value })).toThrow(expect.objectContaining({ code: 'device-limits', message: expect.stringContaining(name) }));
    }
  });

  it('creates both pipelines synchronously and reports compilation errors', async () => {
    const device = new MockDevice();
    await GpuDescender.create(device.asDevice());
    expect(device.pipelines.map((p) => p.constants)).toEqual([{ DIAG: 0 }, { DIAG: 1 }]);
    expect(device.asyncPipelineCalls).toBe(0);
    const broken = new MockDevice();
    broken.compilationMessages = [{ type: 'error', message: 'bad', lineNum: 3, linePos: 4 }];
    await expectDescentError(GpuDescender.create(broken.asDevice()), 'webgpu-error');
  });

  it('binds the §11 table, dispatches one workgroup, and destroys every per-round buffer', async () => {
    const { device, root, mirror, arena, selection, tables, descender, pathCapacity } = await setup();
    const live = new Set(device.liveBuffers);
    const round = await descender.round(arena, tables, { want: 16, maxDepth: 256, pathCapacity });
    expect(device.dispatches.at(-1)!.grid).toEqual([1, 1, 1]);
    const bindings = device.dispatches.at(-1)!.bindings;
    expect([...bindings.keys()].sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    expect(bindings.get(DESCEND_BINDINGS.nodes)).toBe(arena.nodes);
    expect(bindings.get(DESCEND_BINDINGS.edges)).toBe(arena.edges);
    expect(bindings.get(DESCEND_BINDINGS.vl)).toBe(arena.vl);
    expect(bindings.get(DESCEND_BINDINGS.tables)).toBe(tables.buffer);
    expect(new Set(device.liveBuffers)).toEqual(live);
    // Revision 1: a round either fills or stops AMBIGUOUS (§17.3); the checker validates either
    expect([DESCEND_STATUS.FULL, DESCEND_STATUS.AMBIGUOUS]).toContain(round.status.code);
    if (round.status.code === DESCEND_STATUS.FULL) expect(round.records).toHaveLength(16);
    const check = checkRound({ root, virtual: new Map(), options: PUCT, tables: selection, mirror, round });
    expect(check.failures).toEqual([]);
    expect(check.strict).toBe(true);
  });

  it('writes the params the kernel reads', async () => {
    const { device, mirror, arena, tables, descender, pathCapacity } = await setup();
    await descender.round(arena, tables, { want: 7, maxDepth: 99, pathCapacity });
    const params = new DataView(device.dispatches.at(-1)!.bindings.get(DESCEND_BINDINGS.params)!.data.buffer);
    expect([0, 4, 8, 12, 16, 20].map((o) => params.getUint32(o, true))).toEqual([mirror.nodeCount, mirror.edgeCount, tables.length, 7, 99, pathCapacity]);
    expect(params.getFloat32(24, true)).toBe(0);
    expect(params.getUint32(28, true)).toBe(0);
  });

  it('returns diagnostics whose error ratios are within the bound', async () => {
    const { root, mirror, arena, selection, tables, descender, pathCapacity } = await setup();
    const round = await descender.round(arena, tables, { want: 16, maxDepth: 256, pathCapacity, diagnostics: true });
    expect(round.diagStride).toBe(mirror.maxEdgeCount);
    const check = checkRound({ root, virtual: new Map(), options: PUCT, tables: selection, mirror, round });
    expect(check.failures).toEqual([]);
    expect(check.diagnosedEdges).toBeGreaterThan(0);
    expect(check.maxRatio.score).toBeLessThanOrEqual(1);
  });

  it('rejects malformed rounds and destroyed resources', async () => {
    const { arena, tables, descender, pathCapacity } = await setup();
    for (const bad of [{ want: 0 }, { want: 1.5 }, { maxDepth: 0 }, { pathCapacity: -1 }]) {
      await expectDescentError(descender.round(arena, tables, { want: 4, maxDepth: 256, pathCapacity, ...bad }), 'invalid-options');
    }
    const other = new MockDevice();
    const foreign = await uploadSelectionTables(other.asDevice(), buildSelectionTables(PUCT, 8));
    await expectDescentError(descender.round(arena, foreign, { want: 4, maxDepth: 256, pathCapacity }), 'invalid-options');
    arena.destroy();
    await expectDescentError(descender.round(arena, tables, { want: 4, maxDepth: 256, pathCapacity }), 'disposed');
  });

  it('maps device loss, mapping failures and WebGPU errors, and still destroys its buffers', async () => {
    for (const fault of ['map', 'submit', 'lost'] as const) {
      const { device, arena, tables, descender, pathCapacity } = await setup();
      const live = new Set(device.liveBuffers);
      if (fault === 'map') device.failMap = 'mock map failure';
      if (fault === 'submit') device.failAt = { call: 'submit', filter: 'validation', message: 'mock validation' };
      if (fault === 'lost') device.lose();
      await Promise.resolve();
      await expectDescentError(descender.round(arena, tables, { want: 4, maxDepth: 256, pathCapacity }), fault === 'map' ? 'readback-failed' : fault === 'submit' ? 'webgpu-error' : 'device-lost');
      expect(new Set(device.liveBuffers)).toEqual(live);
    }
  });

  it('reports kernel failure statuses unchanged, for the host to act on', async () => {
    const { device, arena, tables, descender, pathCapacity } = await setup();
    // Corrupt one visit sum in the GPU copy only
    const nodes = device.created.find((b) => b === (arena.nodes as unknown))!;
    new DataView(nodes.data.buffer).setUint32(12, 12345, true);
    const round = await descender.round(arena, tables, { want: 4, maxDepth: 256, pathCapacity });
    expect(round.status.code).toBe(DESCEND_STATUS.VISIT_SUM_MISMATCH);
    expect(decodeStatus(new Uint32Array([1, 2, 3, 4]).buffer)).toEqual({ code: 1, walksProduced: 2, failNode: 3, failDetail: 4 });
  });
});

describe('HOST-2 GpuTreeArena', () => {
  it('allocates host-writable, bindable, readable buffers holding the whole mirror', async () => {
    const { device, mirror, arena } = await setup(20);
    for (const b of [arena.nodes, arena.edges, arena.vl]) expect(b.usage).toBe(ARENA_USAGE);
    expect(ARENA_USAGE & BUFFER_USAGE.COPY_DST).toBeTruthy();
    const back = await arena.readBack();
    expect(back.nodes).toEqual(mirror.bytes().nodes);
    expect(back.edges).toEqual(mirror.bytes().edges);
    expect(back.vl).toEqual(mirror.bytes().vl);
    expect(device.created.length).toBeGreaterThan(0);
  });

  it('flushes exactly the dirty ranges and nothing else', async () => {
    const { arena, mirror } = await setup(20);
    const writes = () => [arena.nodes, arena.edges, arena.vl].map((b) => (b as unknown as { writes: string[] }).writes.length);
    const before = writes();
    expect(await arena.flush()).toEqual({ kind: 'ranges', ranges: { nodes: [], edges: [], vl: [] } });
    expect(writes()).toEqual(before);
    mirror.setVirtualLoss(2, 3);
    mirror.setVirtualLoss(3, 1);
    mirror.setVirtualLoss(9, 1);
    const report = await arena.flush();
    expect(report).toEqual({ kind: 'ranges', ranges: { nodes: [], edges: [], vl: [{ start: 2, end: 4 }, { start: 9, end: 10 }] } });
    expect(writes()).toEqual([before[0], before[1], before[2]! + 2]);
    expect((await arena.readBack()).vl).toEqual(mirror.bytes().vl);
  });

  it('reallocates after growth, writes everything, and retires the old buffers until released', async () => {
    const { arena, mirror } = await setup(20);
    const old = [arena.nodes, arena.edges, arena.vl];
    mirror.ensureCapacity(mirror.nodeCapacity, mirror.edgeCapacity);
    expect(await arena.flush()).toEqual({ kind: 'full' });
    expect(arena.nodes).not.toBe(old[0]);
    expect(old.every((b) => !(b as unknown as { destroyed: boolean }).destroyed)).toBe(true);
    arena.releaseRetired();
    expect(old.every((b) => (b as unknown as { destroyed: boolean }).destroyed)).toBe(true);
    const back = await arena.readBack();
    expect(back.nodes).toEqual(mirror.bytes().nodes);
    expect(back.edges).toEqual(mirror.bytes().edges);
  });

  it('refuses buffers beyond the storage binding size, and use after destroy', async () => {
    const device = new MockDevice({ ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 1024 });
    const root = await grownTree(DESCENT_ROOTS[0]![1], PUCT, 5);
    await expectDescentError(GpuTreeArena.create(device.asDevice(), new TreeMirror(root)), 'capacity-exceeded');
    const { arena } = await setup(5);
    arena.destroy();
    arena.destroy();
    await expectDescentError(arena.flush(), 'disposed');
    await expectDescentError(arena.readBack(), 'disposed');
  });
});

describe('reference round and kernel model agree from mid-batch virtual-loss states', () => {
  it.each(DESCENT_ROOTS)('%s', async (_, state) => {
    for (const budget of [1, 100]) {
      const device = new MockDevice();
      device.onDispatch = (context) => descendModelDispatch(context);
      const root = await grownTree(state, PUCT, budget, 16);
      const mirror = new TreeMirror(root);
      const arena = await GpuTreeArena.create(device.asDevice(), mirror);
      const prefix = referenceRound(root, new Map(), 5, PUCT);
      const virtual = new Map<TreeEdge, number>();
      for (const r of prefix.records) if (r.kind === 'LEAF') for (const e of r.edges) virtual.set(e, (virtual.get(e) ?? 0) + 1);
      for (const [e, k] of virtual) mirror.setVirtualLoss(mirror.edgeSlot(e)!, k);
      await arena.flush();
      const want = 16;
      const rootVisits = root.edges.reduce((s, e) => s + e.stats.visits, 0);
      const selection = buildSelectionTables(PUCT, rootVisits + want + 6);
      const tables = await uploadSelectionTables(device.asDevice(), selection);
      const descender = await GpuDescender.create(device.asDevice());
      const round = await descender.round(arena, tables, { want, maxDepth: 256, pathCapacity: want * (mirror.maxNodeDepth + 1) });
      const check = checkRound({ root, virtual, options: PUCT, tables: selection, mirror, round });
      expect(check.failures).toEqual([]);
      // Every model walk is the reference round's walk (Lemma A makes the model strict); an AMBIGUOUS stop ends the round early,
      // so its walks are then a prefix of the reference's, and its partial walk is a prefix of the reference's next walk
      expect(check.strict).toBe(true);
      const reference = referenceRound(root, virtual, want, PUCT);
      const ours = round.records.map((r) => [...round.paths.subarray(r.pathStart, r.pathStart + r.pathLength)]);
      const theirs = reference.records.map((r) => r.edges.map((e) => mirror.edgeSlot(e)!));
      if (round.status.code === DESCEND_STATUS.AMBIGUOUS) {
        expect(ours).toEqual(theirs.slice(0, ours.length));
        const partial = [...round.paths.subarray(round.status.failNode, round.status.failNode + round.status.failDetail)];
        const next = theirs[ours.length] ?? reference.collision!.edges.map((e) => mirror.edgeSlot(e)!);
        expect(partial).toEqual(next.slice(0, partial.length));
      } else {
        expect(ours).toEqual(theirs);
        expect(['FULL', 'COLLISION', 'TERMINAL_CHILD'][round.status.code]).toBe(reference.stop);
      }
      const back = new Uint32Array((await arena.readBack()).vl.slice().buffer);
      for (let slot = 0; slot < mirror.edgeCount; slot++) expect(back[slot]).toBe(check.expectedVirtual.get(mirror.edge(slot)!) ?? 0);
    }
  });
});
