/**
 * Shared harness for the real-WebGPU suite (docs/MILESTONE2_GPU_SELECTION_SPEC.md §8–§9)
 *
 * Every *.gpu-test.ts file calls useGpu() once: it acquires one device on the adapter named by PCZ_GPU_ADAPTER through the P3 host path
 * Setup errors are recorded and rethrown by every test, because Vitest reports tests as skipped when beforeAll throws
 * Selections always go through the real kernel (or a named mutant of it) and GpuSelector; comparisons use test/helpers/equivalence.ts
 */

import { afterAll, beforeAll, expect } from 'vitest';

import type { PuctOptions } from '../../src/index.js';
import { acquireSelectionDevice, type AcquiredDevice, type GpuDeviceLike, type GpuLike } from '../../src/gpu/device.js';
import { MAX_TABLE_LENGTH, NODE, NODE_KIND_EXPANDED, NODE_KIND_TERMINAL } from '../../src/gpu/layout.js';
import { GpuSelector, type GpuSelectionBatch } from '../../src/gpu/select.js';
import { SELECT_STATUS, SELECT_WGSL } from '../../src/gpu/select.wgsl.js';
import { readNodeField, type IndexedTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables, type SelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, uploadSnapshot } from '../../src/gpu/upload.js';
import { EquivalenceStats, analyzeNode, compareResult, errorRatios, selfConsistent, type Comparison } from '../helpers/equivalence.js';

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
export const ADAPTER = env['PCZ_GPU_ADAPTER'];
/** Dawn backend of the adapter, from the runner's listing; the request is restricted to it */
export const BACKEND = env['PCZ_GPU_BACKEND'];
/**
 * The §8 hardware backend allowlist. scripts/run-gpu-tests.mjs keeps an identical copy
 *
 * dawn.node 0.6.2's GPUAdapterInfo has no backend field, so the backend cannot be read back after a request. It is enforced instead by
 * passing Dawn's own `backend=` option: Dawn then enumerates only that backend, so any adapter it returns is on an allowlisted backend
 */
export const HARDWARE_BACKENDS: readonly string[] = Object.freeze(['d3d12', 'vulkan', 'metal']);
const REPORT_DIR = env['PCZ_GPU_REPORT_DIR'];

export interface DawnModule {
  create(options: string[]): GPU;
  globals: Record<string, unknown>;
}

export interface GpuContext {
  readonly dawn: DawnModule;
  readonly acquired: AcquiredDevice;
  readonly device: GpuDeviceLike;
  readonly selector: GpuSelector;
}

export async function loadDawn(): Promise<DawnModule> {
  const specifier: string = 'webgpu';
  const dawn = (await import(specifier)) as DawnModule;
  Object.assign(globalThis, dawn.globals);
  return dawn;
}

/** The dawn.node create() options for the configured adapter: its name, restricted to its allowlisted backend; throws if either is missing */
export function adapterFlags(): string[] {
  if (ADAPTER === undefined || ADAPTER === '') throw new Error('PCZ_GPU_ADAPTER is not set; GPU tests fail rather than skip (use npm run test:gpu)');
  if (BACKEND === undefined || !HARDWARE_BACKENDS.includes(BACKEND)) {
    throw new Error(`PCZ_GPU_BACKEND is ${BACKEND === undefined ? 'not set' : `"${BACKEND}"`}; it must be one of ${HARDWARE_BACKENDS.join(', ')} (use npm run test:gpu)`);
  }
  return [`adapter=${ADAPTER}`, `backend=${BACKEND}`];
}

/** Acquires a device on the configured adapter and backend; fails, never skips, without one */
export async function acquire(dawn: DawnModule): Promise<AcquiredDevice> {
  return acquireSelectionDevice(dawn.create(adapterFlags()) as unknown as GpuLike);
}

/** Registers device setup and teardown for one test file */
export function useGpu(): { readonly ctx: () => GpuContext } {
  let context: GpuContext | null = null;
  let setupError: unknown = null;
  beforeAll(async () => {
    try {
      const dawn = await loadDawn();
      const acquired = await acquire(dawn);
      const selector = await GpuSelector.create(acquired.device);
      context = { dawn, acquired, device: acquired.device, selector };
    } catch (error) {
      setupError = error;
    }
  });
  afterAll(() => {
    context?.selector.dispose();
    context?.device.destroy();
  });
  return {
    ctx: () => {
      if (setupError !== null) throw setupError;
      if (context === null) throw new Error('GPU context is not ready');
      return context;
    },
  };
}

/** The negative controls of §9.3, as exact text substitutions in the normative kernel */
export const MUTANTS = Object.freeze({
  M1: ['let ti = min(n, params.tableLength - 1u);', 'let ti = min(n + 1u, params.tableLength - 1u);'],
  M2: ['q = params.unvisitedValue;', 'q = 0.0;'],
  M3: ['if (pa != pb) { return pa > pb; }', 'if (pa != pb) { return pa < pb; }'],
  M4: ['return ka < kb;', 'return ka > kb;'],
  M5: ['let C = tables[ti];', 'let C = tables[0u];'],
  M6: ['let e = edges[chk.edgeStart + i];', 'let e = edges[chk.edgeStart + i + 1u];'],
} as const);

export type MutantName = keyof typeof MUTANTS;

/** A selector running mutant m through the same host path; the production source is untouched */
export async function mutantSelector(device: GpuDeviceLike, m: MutantName): Promise<GpuSelector> {
  const [from, to] = MUTANTS[m];
  expect(SELECT_WGSL.split(from).length - 1, `${m} must apply exactly once`).toBe(1);
  return GpuSelector.create(device, { kernelSource: SELECT_WGSL.replace(from, to) });
}

export function expandedNodes(tree: IndexedTree): number[] {
  const out: number[] = [];
  for (let i = 0; i < tree.nodeCount; i++) if (readNodeField(tree, i, NODE.kind) === NODE_KIND_EXPANDED) out.push(i);
  return out;
}

/** Tables a little longer than the snapshot needs, so an n + 1 mutant is not hidden by clamping at L − 1 */
export function tablesFor(tree: IndexedTree, options: PuctOptions, length = Math.min(MAX_TABLE_LENGTH, tree.maxVisitSum + 16)): SelectionTables {
  return buildSelectionTables(options, length);
}

export interface Run {
  readonly tables: SelectionTables;
  readonly nodes: readonly number[];
  readonly batch: GpuSelectionBatch;
}

/** Uploads, selects and destroys; nodes defaults to every expanded node */
export async function run(
  ctx: GpuContext,
  tree: IndexedTree,
  options: PuctOptions,
  config: { readonly nodes?: readonly number[]; readonly diagnostics?: boolean; readonly selector?: GpuSelector; readonly tables?: SelectionTables } = {},
): Promise<Run> {
  const tables = config.tables ?? tablesFor(tree, options);
  const nodes = config.nodes ?? expandedNodes(tree);
  const snapshot = await uploadSnapshot(ctx.device, tree);
  const gpuTables = await uploadSelectionTables(ctx.device, tables);
  try {
    const batch = await (config.selector ?? ctx.selector).select(snapshot, gpuTables, nodes, { diagnostics: config.diagnostics === true });
    return { tables, nodes, batch };
  } finally {
    snapshot.destroy();
    gpuTables.destroy();
  }
}

/**
 * Compares every result of a run with the oracle; non-expanded requests must carry the expected status code
 *
 * With diagnostics it also checks self-consistency and records the G11 error ratios
 */
export function compareRun(tree: IndexedTree, result: Run, stats: EquivalenceStats): Comparison[] {
  const comparisons: Comparison[] = [];
  const analyses = new Map<number, ReturnType<typeof analyzeNode>>();
  result.nodes.forEach((node, r) => {
    const gpu = result.batch.results[r]!;
    if (node >= tree.nodeCount) {
      expect(gpu.status, `request ${r} for missing node ${node}`).toBe(SELECT_STATUS.INVALID_NODE);
      return;
    }
    if (readNodeField(tree, node, NODE.kind) === NODE_KIND_TERMINAL) {
      expect(gpu.status, `request ${r} for terminal node ${node}`).toBe(SELECT_STATUS.TERMINAL_NODE);
      return;
    }
    let analysis = analyses.get(node);
    if (analysis === undefined) {
      analysis = analyzeNode(tree, result.tables, node);
      analyses.set(node, analysis);
    }
    const comparison = compareResult(analysis, gpu);
    stats.add(comparison);
    comparisons.push(comparison);
    const diag = result.batch.diagnostics;
    if (diag !== null) {
      const offset = r * result.batch.diagStride * 3;
      stats.selfConsistencyChecks++;
      expect(selfConsistent(analysis, diag, offset, gpu.localIndex), `self-consistency at node ${node}`).toBe(true);
      stats.addRatios(errorRatios(analysis, diag, offset));
    }
  });
  return comparisons;
}

/** Asserts zero FAIL, and prints the first failures if any */
export function expectNoFailures(stats: EquivalenceStats, label: string): void {
  expect(stats.failures.map((f) => `${label}: node ${f.node}: ${f.detail}`)).toEqual([]);
}

/**
 * Asserts that every classified selection is EXACT: zero FAIL and zero NEAR_TIE
 *
 * For curated fixtures, where §7.4 makes any NEAR_TIE a failure. Tests with predicted near-ties (G1, G2) assert their predicted class instead
 */
export function expectAllExact(stats: EquivalenceStats, label: string): void {
  expectNoFailures(stats, label);
  expect(stats.nearTies.map((t) => `${label}: node ${t.node}: NEAR_TIE ${t.reasons.join(', ')} (oracle ${t.oracleIndex}, gpu ${t.gpuIndex})`)).toEqual([]);
  expect(stats.counts.NEAR_TIE, `${label}: NEAR_TIE count`).toBe(0);
  expect(stats.counts.EXACT, `${label}: EXACT count`).toBe(stats.total);
  expect(stats.total, `${label}: classified selections`).toBeGreaterThan(0);
}

const slug = (name: string) => name.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '');

/** Writes a JSON record for the runner's report; a no-op outside the runner */
export async function writeReport(name: string, data: unknown): Promise<void> {
  if (REPORT_DIR === undefined || ADAPTER === undefined) return;
  interface Fs {
    mkdirSync(path: string, options: { recursive: true }): void;
    writeFileSync(path: string, data: string): void;
  }
  const fs = (await import('node:' + 'fs')) as Fs;
  const dir = `${REPORT_DIR}/${slug(ADAPTER)}`;
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(`${dir}/${name}.json`, JSON.stringify(data, null, 2));
}
