/**
 * Immutable upload of a tree snapshot and its lookup tables (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3.2, §3.5)
 *
 * The node, edge, and table buffers are created mappedAtCreation with usage STORAGE | COPY_SRC and without COPY_DST,
 * so after creation no queue write or copy can target them, and the kernel binds them read-only
 * COPY_SRC exists only so tests can read the bytes back and confirm they never changed (G9)
 */

import { BUFFER_USAGE, maxStorageBytes, withErrorScopes, type GpuBufferLike, type GpuDeviceLike } from './device.js';
import { GpuSelectionError } from './errors.js';
import { EDGE_RECORD_BYTES, NODE_HEADER_BYTES } from './layout.js';
import type { IndexedTree } from './snapshot.js';
import type { SelectionTables } from './tables.js';

/** Usage of every immutable buffer: bindable as storage and readable by copy, never writable after creation */
export const IMMUTABLE_USAGE = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC;

/** The parts of an IndexedTree the GPU needs; P4's raw test snapshots supply these directly */
export type SnapshotBytes = Pick<IndexedTree, 'nodeCount' | 'edgeCount' | 'nodeBytes' | 'edgeBytes' | 'maxVisitSum' | 'maxEdgeCount'>;

export interface GpuTreeSnapshot {
  readonly device: GpuDeviceLike;
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly maxVisitSum: number;
  readonly maxEdgeCount: number;
  readonly nodes: GpuBufferLike;
  readonly edges: GpuBufferLike;
  readonly destroyed: boolean;
  /** Destroys both buffers; idempotent */
  destroy(): void;
}

export interface GpuSelectionTables {
  readonly device: GpuDeviceLike;
  /** L: the tables cover n = 0..L−1 */
  readonly length: number;
  readonly unvisitedValue32: number;
  readonly buffer: GpuBufferLike;
  readonly destroyed: boolean;
  destroy(): void;
}

/**
 * Uploads a snapshot's node headers and edge records
 *
 * A snapshot with no edges still gets a one-record edge buffer of zeros, because a binding must be at least one array element;
 * no node references it, since every node then has edgeCount 0
 *
 * @throws GpuSelectionError with code 'invalid-request' for inconsistent byte lengths, 'device-limits' for a buffer the device cannot bind,
 *         or 'webgpu-error' for an error reported by WebGPU
 */
export async function uploadSnapshot(device: GpuDeviceLike, tree: SnapshotBytes): Promise<GpuTreeSnapshot> {
  const { nodeCount, edgeCount, nodeBytes, edgeBytes, maxVisitSum, maxEdgeCount } = tree;
  for (const [name, value] of [['nodeCount', nodeCount], ['edgeCount', edgeCount], ['maxVisitSum', maxVisitSum], ['maxEdgeCount', maxEdgeCount]] as const) {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new GpuSelectionError('invalid-request', `Snapshot ${name} must be a nonnegative integer, received ${String(value)}`);
    }
  }
  if (nodeCount < 1) throw new GpuSelectionError('invalid-request', 'A snapshot needs at least one node');
  if (!(nodeBytes instanceof Uint8Array) || nodeBytes.byteLength !== nodeCount * NODE_HEADER_BYTES) {
    throw new GpuSelectionError('invalid-request', `Node bytes must be ${nodeCount} × ${NODE_HEADER_BYTES} bytes`);
  }
  if (!(edgeBytes instanceof Uint8Array) || edgeBytes.byteLength !== edgeCount * EDGE_RECORD_BYTES) {
    throw new GpuSelectionError('invalid-request', `Edge bytes must be ${edgeCount} × ${EDGE_RECORD_BYTES} bytes`);
  }
  const edgeSize = Math.max(edgeCount, 1) * EDGE_RECORD_BYTES;
  checkSize(device, 'node buffer', nodeBytes.byteLength);
  checkSize(device, 'edge buffer', edgeSize);

  const created: GpuBufferLike[] = [];
  try {
    const [nodes, edges] = await withErrorScopes(device, 'snapshot upload', () => [
      immutableBuffer(device, nodeBytes, nodeBytes.byteLength, 'pcz-nodes', created),
      immutableBuffer(device, edgeBytes, edgeSize, 'pcz-edges', created),
    ]);
    let destroyed = false;
    const snapshot: GpuTreeSnapshot = {
      device,
      nodeCount,
      edgeCount,
      maxVisitSum,
      maxEdgeCount,
      nodes: nodes!,
      edges: edges!,
      get destroyed() {
        return destroyed;
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        nodes!.destroy();
        edges!.destroy();
      },
    };
    return Object.freeze(snapshot);
  } catch (error) {
    for (const buffer of created) buffer.destroy();
    throw error;
  }
}

/**
 * Uploads lookup tables built by buildSelectionTables
 *
 * @throws GpuSelectionError with code 'invalid-request', 'device-limits', or 'webgpu-error'
 */
export async function uploadSelectionTables(device: GpuDeviceLike, tables: SelectionTables): Promise<GpuSelectionTables> {
  const { length, packed, unvisitedValue32 } = tables;
  if (!Number.isSafeInteger(length) || length < 1 || !(packed instanceof Float32Array) || packed.length !== 2 * length) {
    throw new GpuSelectionError('invalid-request', 'Tables must come from buildSelectionTables: 2 × length float32 values');
  }
  const bytes = new Uint8Array(packed.buffer, packed.byteOffset, packed.byteLength);
  checkSize(device, 'table buffer', bytes.byteLength);
  const created: GpuBufferLike[] = [];
  try {
    const buffer = await withErrorScopes(device, 'table upload', () => immutableBuffer(device, bytes, bytes.byteLength, 'pcz-tables', created));
    let destroyed = false;
    return Object.freeze({
      device,
      length,
      unvisitedValue32,
      buffer,
      get destroyed() {
        return destroyed;
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        buffer.destroy();
      },
    });
  } catch (error) {
    for (const b of created) b.destroy();
    throw error;
  }
}

function checkSize(device: GpuDeviceLike, what: string, bytes: number): void {
  const limit = maxStorageBytes(device.limits);
  if (bytes > limit) {
    throw new GpuSelectionError('device-limits', `The ${what} needs ${bytes} bytes, above this device's storage binding limit of ${limit}`);
  }
}

function immutableBuffer(device: GpuDeviceLike, bytes: Uint8Array, size: number, label: string, created: GpuBufferLike[]): GpuBufferLike {
  const buffer = device.createBuffer({ size, usage: IMMUTABLE_USAGE, mappedAtCreation: true, label });
  created.push(buffer);
  // Rest of a padded buffer stays zero, as mappedAtCreation guarantees
  new Uint8Array(buffer.getMappedRange()).set(bytes);
  buffer.unmap();
  return buffer;
}
