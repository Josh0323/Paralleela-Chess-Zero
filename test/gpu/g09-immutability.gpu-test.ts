/**
 * G9 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §9.3) and the P4 lifecycle checks on real hardware
 *
 * Immutability: after 1,000 dispatches (half with diagnostics) the node, edge and table buffers read back byte-equal to the upload,
 * their usage lacks COPY_DST, and WebGPU itself rejects a queue write into them
 * Lifecycle: repeated dispatches give identical results; destroyed snapshots and tables, a disposed selector, and a lost device
 * (destroyed before a call, or while a dispatch is in flight) all fail explicitly with their own codes
 */

import { afterAll, describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, type PuctOptions } from '../../src/index.js';
import { BUFFER_USAGE, MAP_MODE_READ, type GpuBufferLike } from '../../src/gpu/device.js';
import { GpuSelectionError } from '../../src/gpu/errors.js';
import { GpuSelector } from '../../src/gpu/select.js';
import { IMMUTABLE_USAGE, uploadSelectionTables, uploadSnapshot } from '../../src/gpu/upload.js';
import { EquivalenceStats } from '../helpers/equivalence.js';
import { ADAPTER, acquire, compareRun, expandedNodes, expectNoFailures, loadDawn, tablesFor, useGpu, writeReport } from './harness.js';
import { largeTree } from './trees.js';

const gpu = useGpu();
const OPTIONS: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };
const record: Record<string, unknown> = {};
afterAll(() => writeReport('g09', record));

async function readBack(buffer: GpuBufferLike): Promise<Uint8Array> {
  const device = gpu.ctx().device as unknown as GPUDevice;
  const staging = device.createBuffer({ size: buffer.size, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer as unknown as GPUBuffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(MAP_MODE_READ);
  const bytes = new Uint8Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return bytes;
}

async function expectCode(promise: Promise<unknown>, codes: readonly string[]): Promise<string> {
  try {
    await promise;
  } catch (error) {
    expect(error).toBeInstanceOf(GpuSelectionError);
    expect(codes).toContain((error as GpuSelectionError).code);
    return (error as GpuSelectionError).code;
  }
  throw new Error(`expected one of ${codes.join(', ')}, but the call succeeded`);
}

describe(`G9 immutability and lifecycle on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('keeps nodes, edges and tables byte-identical over 1,000 dispatches, with identical results every time', async () => {
    const { device, selector } = gpu.ctx();
    const { tree } = (await largeTree())[0]!;
    const tables = tablesFor(tree, OPTIONS);
    const snapshot = await uploadSnapshot(device, tree);
    const gpuTables = await uploadSelectionTables(device, tables);
    try {
      for (const buffer of [snapshot.nodes, snapshot.edges, gpuTables.buffer]) {
        expect(buffer.usage).toBe(IMMUTABLE_USAGE);
        expect(buffer.usage & BUFFER_USAGE.COPY_DST).toBe(0);
      }
      const nodes = expandedNodes(tree);
      const first = await selector.select(snapshot, gpuTables, nodes);
      const stats = new EquivalenceStats();
      compareRun(tree, { tables, nodes, batch: first }, stats);
      expectNoFailures(stats, 'first dispatch');
      const expected = JSON.stringify(first.results);
      let differing = 0;
      for (let i = 1; i < 1000; i++) {
        const batch = await selector.select(snapshot, gpuTables, nodes, { diagnostics: i % 2 === 0 });
        if (JSON.stringify(batch.results) !== expected) differing++;
      }
      expect(differing).toBe(0);
      const edgeBytes = await readBack(snapshot.edges);
      expect(await readBack(snapshot.nodes)).toEqual(tree.nodeBytes);
      expect(edgeBytes.subarray(0, tree.edgeBytes.byteLength)).toEqual(tree.edgeBytes);
      expect(await readBack(gpuTables.buffer)).toEqual(new Uint8Array(tables.packed.buffer));
      record['dispatches'] = 1000;
      record['requestsPerDispatch'] = nodes.length;
      record['bytesChecked'] = tree.nodeBytes.byteLength + tree.edgeBytes.byteLength + tables.packed.byteLength;

      // WebGPU itself refuses to write into a buffer without COPY_DST
      const raw = device as unknown as GPUDevice;
      raw.pushErrorScope('validation');
      raw.queue.writeBuffer(snapshot.nodes as unknown as GPUBuffer, 0, new Uint8Array(32));
      const error = await raw.popErrorScope();
      expect(error, 'writeBuffer into an immutable buffer must be a validation error').not.toBeNull();
      expect(await readBack(snapshot.nodes)).toEqual(tree.nodeBytes);
      record['writeRejected'] = error?.message.slice(0, 120);
    } finally {
      snapshot.destroy();
      gpuTables.destroy();
    }
  });

  it('fails explicitly after destroy, dispose, and device loss before a call', async () => {
    const dawn = await loadDawn();
    const acquired = await acquire(dawn);
    const selector = await GpuSelector.create(acquired.device);
    const { tree } = (await largeTree())[0]!;
    const snapshot = await uploadSnapshot(acquired.device, tree);
    const tables = await uploadSelectionTables(acquired.device, tablesFor(tree, OPTIONS));
    expect((await selector.select(snapshot, tables, [0])).results[0]!.status).toBe(0);

    snapshot.destroy();
    record['afterSnapshotDestroy'] = await expectCode(selector.select(snapshot, tables, [0]), ['resource-destroyed']);
    const second = await uploadSnapshot(acquired.device, tree);
    tables.destroy();
    record['afterTablesDestroy'] = await expectCode(selector.select(second, tables, [0]), ['resource-destroyed']);
    const tables2 = await uploadSelectionTables(acquired.device, tablesFor(tree, OPTIONS));
    const other = await GpuSelector.create(acquired.device);
    other.dispose();
    record['afterDispose'] = await expectCode(other.select(second, tables2, [0]), ['resource-destroyed']);

    acquired.device.destroy();
    const lost = await acquired.device.lost;
    record['lostReason'] = lost.reason;
    record['afterDeviceDestroy'] = await expectCode(selector.select(second, tables2, [0]), ['device-lost']);
  });

  it('fails explicitly, without crashing, when the device is destroyed while a dispatch is in flight', async () => {
    const dawn = await loadDawn();
    const acquired = await acquire(dawn);
    const selector = await GpuSelector.create(acquired.device);
    const { tree } = (await largeTree())[0]!;
    const snapshot = await uploadSnapshot(acquired.device, tree);
    const tables = await uploadSelectionTables(acquired.device, tablesFor(tree, OPTIONS));
    const nodes = Array.from({ length: 200_000 }, (_, i) => i % tree.nodeCount);
    // select() submits its first chunk synchronously, before its first await, so this destroy lands while that work is pending
    const pending = selector.select(snapshot, tables, nodes, { diagnostics: true });
    acquired.device.destroy();
    record['inFlightLoss'] = await expectCode(pending, ['device-lost', 'readback-failed', 'webgpu-error']);
    await acquired.device.lost;
    record['afterInFlightLoss'] = await expectCode(selector.select(snapshot, tables, [0]), ['device-lost']);
  });
});
