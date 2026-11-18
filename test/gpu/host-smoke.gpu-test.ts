/**
 * P3 hardware smoke test: the host path dispatches the real kernel and reads results back on a real adapter
 *
 * This checks one hand-worked node, status codes, diagnostics readback, a 2D grid, real usage constants, and cleanup
 * It is NOT the P4 parity suite and makes no claim of CPU/GPU equivalence beyond these hand-checked values
 *
 * Run: PCZ_GPU_ADAPTER="<dawn adapter name>" PCZ_GPU_BACKEND=<d3d12|vulkan|metal> npx vitest run --config vitest.gpu.config.ts
 * Without PCZ_GPU_ADAPTER and an allowlisted PCZ_GPU_BACKEND, or without that hardware adapter, every test fails; nothing is skipped
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import type { MoveId } from '../../src/index.js';
import { BUFFER_USAGE, MAP_MODE_READ, acquireSelectionDevice, type AcquiredDevice, type GpuLike } from '../../src/gpu/device.js';
import { NONE } from '../../src/gpu/layout.js';
import { encodeMoveKey } from '../../src/gpu/move-key.js';
import { GpuSelector } from '../../src/gpu/select.js';
import { SELECT_STATUS } from '../../src/gpu/select.wgsl.js';
import { serializeTree, type TreeInput } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { IMMUTABLE_USAGE, uploadSelectionTables, uploadSnapshot, type GpuSelectionTables, type GpuTreeSnapshot } from '../../src/gpu/upload.js';
import { edgeOf, expanded } from '../helpers/gpu.js';
import { ADAPTER, adapterFlags } from './harness.js';

interface DawnModule {
  create(options: string[]): GPU;
  globals: Record<string, unknown>;
}

// Root (node 0): N = [3, 1, 0], W = [1.5, 0.5, 0], P = [0.5, 0.3, 0.2], so n = 4 and, with c_puct = 1 and unvisited 0,
// scores are 0.5 + 0.25, 0.5 + 0.3, 0 + 0.4: edge 1 (d2d4) wins
// Its first child (node 1) has no visits, so n = 0, every score is 0, and the prior tie of a7a6 and c7c6 goes to the smaller key, a7a6
const child: TreeInput = expanded([edgeOf('c7c6', 0.4), edgeOf('b7b6', 0.2), edgeOf('a7a6', 0.4)]);
const ROOT: TreeInput = expanded([
  { action: 'e2e4' as MoveId, prior: 0.5, visits: 3, totalValue: 1.5, child },
  edgeOf('d2d4', 0.3, 1, 0.5),
  edgeOf('c2c4', 0.2),
]);
const TREE = serializeTree(ROOT);

let acquired: AcquiredDevice;
let selector: GpuSelector;
let snapshot: GpuTreeSnapshot;
let tables: GpuSelectionTables;
let dawnGlobals: Record<string, unknown>;
let setupError: unknown = null;

/** Vitest reports tests as skipped when beforeAll throws, so setup errors are recorded and rethrown by every test instead */
function ready(): void {
  if (setupError !== null) throw setupError;
}

beforeAll(async () => {
  try {
    await setup();
  } catch (error) {
    setupError = error;
  }
});

async function setup(): Promise<void> {
  const flags = adapterFlags();
  const specifier: string = 'webgpu';
  const dawn = (await import(specifier)) as DawnModule;
  dawnGlobals = dawn.globals;
  Object.assign(globalThis, dawn.globals);
  acquired = await acquireSelectionDevice(dawn.create(flags) as unknown as GpuLike);
  selector = await GpuSelector.create(acquired.device);
  snapshot = await uploadSnapshot(acquired.device, TREE);
  tables = await uploadSelectionTables(acquired.device, buildSelectionTables({ exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 }, TREE.maxVisitSum + 1));
  console.log(`P3 smoke on ${acquired.adapter.vendor} ${acquired.adapter.architecture} (${acquired.adapter.description})`);
}

afterAll(() => {
  snapshot?.destroy();
  tables?.destroy();
  selector?.dispose();
  acquired?.device.destroy();
});

describe(`P3 host smoke test on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('runs on a hardware adapter with the real WebGPU usage constants', () => {
    ready();
    expect(acquired.adapter.isFallbackAdapter).toBe(false);
    const usage = dawnGlobals['GPUBufferUsage'] as Record<string, number>;
    for (const [name, value] of Object.entries(BUFFER_USAGE)) expect(usage[name], name).toBe(value);
    expect((dawnGlobals['GPUMapMode'] as Record<string, number>)['READ']).toBe(MAP_MODE_READ);
    expect(snapshot.nodes.usage).toBe(IMMUTABLE_USAGE);
    expect(snapshot.edges.usage).toBe(IMMUTABLE_USAGE);
    expect(tables.buffer.usage).toBe(IMMUTABLE_USAGE);
  });

  it('dispatches, reads back, and returns the hand-worked selections and status codes', async () => {
    ready();
    const batch = await selector.select(snapshot, tables, [0, 1, 2, TREE.nodeCount, NONE, 0]);
    const [root, tie, terminalNode, past, none, again] = batch.results;
    // Breadth-first: node 1 is e2e4's child, node 2 is d2d4's terminal child
    expect(root).toEqual({ status: SELECT_STATUS.OK, localIndex: 1, edgeSlot: 1, child: 2, parentVisits: 4, moveKey: encodeMoveKey('d2d4' as MoveId) });
    expect(tie).toEqual({ status: SELECT_STATUS.OK, localIndex: 2, edgeSlot: 5, child: NONE, parentVisits: 0, moveKey: encodeMoveKey('a7a6' as MoveId) });
    expect(terminalNode!.status).toBe(SELECT_STATUS.TERMINAL_NODE);
    expect([past!.status, none!.status]).toEqual([SELECT_STATUS.INVALID_NODE, SELECT_STATUS.INVALID_NODE]);
    expect(again).toEqual(root);
  });

  it('reads back diagnostics for each (request, edge)', async () => {
    ready();
    const batch = await selector.select(snapshot, tables, [0], { diagnostics: true });
    expect(batch.diagStride).toBe(3);
    const d = [...batch.diagnostics!];
    // q, u, score for the root's three edges, within float32 rounding of the hand values
    const expected = [0.5, 0.25, 0.75, 0.5, 0.3, 0.8, 0, 0.4, 0.4];
    d.forEach((x, i) => expect(Math.abs(x - expected[i]!)).toBeLessThanOrEqual(2 ** -20));
  });

  it('uses a 2D grid for more than 65535 requests and returns every result in request order', async () => {
    ready();
    const nodes = Array.from({ length: 70_000 }, (_, i) => i % 2);
    const batch = await selector.select(snapshot, tables, nodes);
    expect(batch.dispatches).toEqual([{ requests: 70_000, gridWidth: 65535, gridHeight: 2 }]);
    const single = (await selector.select(snapshot, tables, [0, 1])).results;
    batch.results.forEach((r, i) => {
      if (r.edgeSlot !== single[i % 2]!.edgeSlot || r.status !== 0) expect([i, r]).toEqual([i, single[i % 2]]);
    });
    expect(batch.results).toHaveLength(70_000);
  });
});
