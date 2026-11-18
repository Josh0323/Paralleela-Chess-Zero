/**
 * dawn.node object lifetime (P4 requirement 7; docs/MILESTONE2_GPU_SELECTION_SPEC.md §2)
 *
 * dawn.node 0.6.2 segfaults when the GPU object from create() is collected while its device is in use. acquireSelectionDevice
 * keeps the GPU and adapter objects reachable through a WeakMap keyed by the device. These tests force garbage collection
 * (vitest.gpu.config.ts passes --expose-gc) around repeated acquisition, dispatch and destruction, with the caller holding
 * nothing but the device or the selector. A crash would end this worker, so the runner reports it as CRASHED, never as passed
 */

import { afterAll, describe, expect, it } from 'vitest';

import type { PuctOptions } from '../../src/index.js';
import { GpuSelector } from '../../src/gpu/select.js';
import { serializeTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, uploadSnapshot } from '../../src/gpu/upload.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { edgeOf, expanded } from '../helpers/gpu.js';
import { ADAPTER, acquire, compareRun, expectNoFailures, loadDawn, writeReport } from './harness.js';

const record: Record<string, unknown> = {};
afterAll(() => writeReport('lifetime', record));

const OPTIONS: PuctOptions = { exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0 };
const TREE = serializeTree(expanded([edgeOf('e2e4', 0.5, 3, 1.5), edgeOf('d2d4', 0.3, 1, 0.5), edgeOf('c2c4', 0.2)]));

async function collect(): Promise<void> {
  const gc = (globalThis as { gc?: () => void }).gc;
  if (typeof gc !== 'function') throw new Error('globalThis.gc is unavailable; vitest.gpu.config.ts must pass --expose-gc');
  for (let i = 0; i < 3; i++) {
    gc();
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

async function selectOnce(selector: GpuSelector): Promise<void> {
  const snapshot = await uploadSnapshot(selector.device, TREE);
  const tables = await uploadSelectionTables(selector.device, buildSelectionTables(OPTIONS, 8));
  try {
    const batch = await selector.select(snapshot, tables, [0, 0, 1]);
    const stats = new EquivalenceStats();
    compareRun(TREE, { tables: buildSelectionTables(OPTIONS, 8), nodes: [0, 0, 1], batch }, stats);
    expectNoFailures(stats, 'lifetime');
  } finally {
    snapshot.destroy();
    tables.destroy();
  }
}

describe(`dawn.node object lifetime on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('survives 10 cycles of acquire, forced GC, dispatch, destroy and forced GC, holding only the device', async () => {
    const dawn = await loadDawn();
    for (let cycle = 0; cycle < 10; cycle++) {
      // The GPU object is created inside acquire() and never stored by this test
      const { device } = await acquire(dawn);
      await collect();
      const selector = await GpuSelector.create(device);
      await collect();
      await selectOnce(selector);
      selector.dispose();
      device.destroy();
      await collect();
    }
    record['cycles'] = 10;
  });

  it('keeps a long-lived selector usable through 200 dispatches with forced GC every 20, holding only the selector', async () => {
    const dawn = await loadDawn();
    let selector: GpuSelector | null = await GpuSelector.create((await acquire(dawn)).device);
    await collect();
    for (let i = 0; i < 200; i++) {
      await selectOnce(selector);
      if (i % 20 === 19) await collect();
    }
    selector.device.destroy();
    selector = null;
    await collect();
    record['longLivedDispatches'] = 200;
  });

  it('runs several selectors on one device through forced GC', async () => {
    const dawn = await loadDawn();
    const { device } = await acquire(dawn);
    const selectors = await Promise.all([GpuSelector.create(device), GpuSelector.create(device), GpuSelector.create(device)]);
    await collect();
    for (const s of selectors) await selectOnce(s);
    device.destroy();
    expect(selectors.every((s) => !s.disposed)).toBe(true);
    record['selectorsPerDevice'] = selectors.length;
  });
});
