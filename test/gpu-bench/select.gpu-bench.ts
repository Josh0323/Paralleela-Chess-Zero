/**
 * P5 selection-only microbenchmark (docs/MILESTONE2_GPU_SELECTION_SPEC.md §10, §15)
 *
 * Run with `npm run bench:gpu-select`, which runs this file once per hardware adapter in its own process (PCZ_GPU_ADAPTER)
 * It is not part of `npm test` or `npm run test:gpu`: neither config matches *.gpu-bench.ts
 *
 * What is compared, for each workload and batch size, on identical inputs:
 * - CPU reference: a loop of Stage 1 selectPuctAction over the requested nodes' f64 edge lists (prebuilt from the same IndexedTree
 *   side tables), including Stage 1's per-call validation and its per-edge score objects
 * - CPU lean: test/helpers/lean-select.ts, only the kernel's per-request work in f64 (no validation, no allocation); its pick must
 *   equal the reference's on every request
 * The four measurements (CPU reference, CPU lean, GPU end-to-end, GPU phases) run once per repetition in an order rotated by a
 * seeded shuffle (test/helpers/bench-order.ts); the seed and every order are recorded
 * - GPU end-to-end: the production GpuSelector.select on a resident snapshot, unchanged
 * - GPU phases: a bench-only replica of GpuSelector's dispatch (same SELECT_WGSL, pipeline constants, bindings, encodeParams and
 *   decodeResults) that stops the clock between phases and adds compute-pass timestamp queries; its results must be bit-identical
 *   to the production path's
 * Every GPU result is classified against the CPU oracle with the unchanged P4 rule (test/helpers/equivalence.ts); any FAIL fails the run
 *
 * Timing: performance.now() on the host; GPU execution only from timestamp-query (begin/end of the compute pass), with Dawn's
 * timestamp quantization disabled so the values have nanosecond resolution rather than 2^16 ns steps
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, ChessState, createRng, selectPuctAction, type ActionEdge, type PuctOptions } from '../../src/index.js';
import { BUFFER_USAGE, MAP_MODE_READ, SOFTWARE_ADAPTER_PATTERN, checkDeviceLimits, type GpuDeviceLike } from '../../src/gpu/device.js';
import { NODE, NODE_KIND_EXPANDED } from '../../src/gpu/layout.js';
import { GpuSelector, decodeResults, dispatchGrid, encodeParams, type GpuSelectionResult } from '../../src/gpu/select.js';
import { PARAMS_BYTES, SELECT_BINDINGS, SELECT_DIAG_OVERRIDE, SELECT_ENTRY_POINT, SELECT_RESULT_BYTES, SELECT_WGSL } from '../../src/gpu/select.wgsl.js';
import { nodeActionEdges, readNodeField, serializeTree, type IndexedTree } from '../../src/gpu/snapshot.js';
import { buildSelectionTables, type SelectionTables } from '../../src/gpu/tables.js';
import { uploadSelectionTables, uploadSnapshot, type GpuSelectionTables, type GpuTreeSnapshot } from '../../src/gpu/upload.js';
import type { TreeView } from '../../src/mcts/index.js';
import { EquivalenceStats, analyzeNode, compareResult, type NodeAnalysis } from '../helpers/equivalence.js';
import { measurementOrders } from '../helpers/bench-order.js';
import { hashEvaluator, randomPositions, searchTree } from '../helpers/gpu.js';
import { buildLeanTree, leanSelect } from '../helpers/lean-select.js';
import { loadDawn, type DawnModule } from '../gpu/harness.js';

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const ADAPTER = env['PCZ_GPU_ADAPTER'];
const OUT_DIR = env['PCZ_BENCH_OUT'];
/** PCZ_BENCH_SMOKE=1 exercises every code path with tiny repetition counts; its numbers are not benchmark results */
const SMOKE = env['PCZ_BENCH_SMOKE'] === '1';

/** §15.1: batch sizes, seeds, and repetition schedule, fixed before any measurement */
const BATCH_SIZES: readonly number[] = SMOKE ? [1, 256] : [1, 16, 256, 4096, 65536];
const REQUEST_SEED = 565;
/** Seed of the measurement-order rotation; the seed of one (workload, batch size) is ORDER_SEED + 100003 · workload + size */
const ORDER_SEED = 2027;
const METHODS = ['cpuReference', 'cpuLean', 'gpuEndToEnd', 'gpuPhases'] as const;
const schedule = (b: number): { warmup: number; reps: number } =>
  SMOKE ? { warmup: 1, reps: 3 } : b <= 256 ? { warmup: 20, reps: 50 } : b <= 4096 ? { warmup: 10, reps: 30 } : { warmup: 5, reps: 15 };
const UPLOAD_SCHEDULE = SMOKE ? { warmup: 1, reps: 2 } : { warmup: 3, reps: 20 };
const PIPELINE_REPS = SMOKE ? 2 : 10;
const OPTIONS: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

const now = (): number => performance.now();
const gc = (): void => (globalThis as { gc?: () => void }).gc?.();

export interface Summary {
  readonly n: number;
  readonly median: number;
  readonly mean: number;
  readonly stdev: number;
  readonly cv: number;
  readonly min: number;
  readonly p10: number;
  readonly p90: number;
  readonly max: number;
}

function summarize(samples: readonly number[]): Summary {
  const s = [...samples].sort((a, b) => a - b);
  const n = s.length;
  const q = (p: number) => {
    const x = p * (n - 1);
    const lo = Math.floor(x);
    return s[lo]! + (s[Math.min(lo + 1, n - 1)]! - s[lo]!) * (x - lo);
  };
  const mean = s.reduce((a, b) => a + b, 0) / n;
  const stdev = n > 1 ? Math.sqrt(s.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  return { n, median: q(0.5), mean, stdev, cv: mean === 0 ? 0 : stdev / mean, min: s[0]!, p10: q(0.1), p90: q(0.9), max: s[n - 1]! };
}

/** Runs warm-up iterations, then measured repetitions, each timed by the callback's own return value (ms) */
async function measure(plan: { warmup: number; reps: number }, once: () => Promise<number> | number): Promise<number[]> {
  for (let i = 0; i < plan.warmup; i++) await once();
  gc();
  const out: number[] = [];
  for (let i = 0; i < plan.reps; i++) out.push(await once());
  return out;
}

// ---- Device: the P3 hardware filter and limit check, plus the timestamp-query feature ----

interface BenchDevice {
  readonly gpu: GPU;
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly like: GpuDeviceLike;
  readonly acquireMs: number;
}

async function acquireBenchDevice(dawn: DawnModule): Promise<BenchDevice> {
  if (ADAPTER === undefined || ADAPTER === '') throw new Error('PCZ_GPU_ADAPTER is not set; use npm run bench:gpu-select');
  const t0 = now();
  // timestamp_quantization rounds timestamps to 2^16 ns by default in Dawn; it changes reported times only, never computation
  const gpu = dawn.create([`adapter=${ADAPTER}`, 'disable-dawn-features=timestamp_quantization']);
  const adapter = await gpu.requestAdapter();
  if (adapter === null) throw new Error(`Adapter ${ADAPTER} is not available`);
  const info = adapter.info;
  const name = `${info.vendor} ${info.architecture} ${info.device} ${info.description} ${ADAPTER}`;
  if ((info as { isFallbackAdapter?: boolean }).isFallbackAdapter === true || SOFTWARE_ADAPTER_PATTERN.test(name)) throw new Error(`${ADAPTER} is a software adapter`);
  if (!adapter.features.has('timestamp-query')) throw new Error(`${ADAPTER} does not support timestamp-query; kernel time cannot be measured`);
  const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
  const acquireMs = now() - t0;
  const like = device as unknown as GpuDeviceLike;
  checkDeviceLimits(like.limits);
  return { gpu, adapter, device, like, acquireMs };
}

// ---- Instrumented replica of GpuSelector's single-chunk dispatch (src/gpu/select.ts #dispatch, DIAG = false) ----

interface PhaseSample {
  /** Buffer creation, request and Params writes, bind group, encoding, and submit: host time until submit() returns */
  readonly encodeSubmitMs: number;
  /** From submit() returning until queue.onSubmittedWorkDone() resolves: queueing, GPU execution, and completion signalling */
  readonly submitToDoneMs: number;
  /** End − begin timestamp of the compute pass, on the GPU clock */
  readonly kernelMs: number;
  /** mapAsync of the already-complete staging buffer, copy out, unmap */
  readonly readbackMs: number;
  /** decodeResults of the copied bytes */
  readonly decodeMs: number;
  readonly totalMs: number;
}

class InstrumentedDispatch {
  readonly #device: GPUDevice;
  readonly #pipeline: GPUComputePipeline;
  readonly #querySet: GPUQuerySet;
  readonly #resolve: GPUBuffer;
  readonly #resolveStaging: GPUBuffer;

  constructor(device: GPUDevice) {
    this.#device = device;
    const module = device.createShaderModule({ code: SELECT_WGSL, label: 'pcz-select-bench' });
    this.#pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: SELECT_ENTRY_POINT, constants: { [SELECT_DIAG_OVERRIDE]: 0 } },
      label: 'pcz-select-bench',
    });
    this.#querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    this.#resolve = device.createBuffer({ size: 16, usage: BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC });
    this.#resolveStaging = device.createBuffer({ size: 16, usage: BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST });
  }

  async run(snapshot: GpuTreeSnapshot, tables: GpuSelectionTables, requests: Uint32Array): Promise<{ sample: PhaseSample; results: GpuSelectionResult[] }> {
    const device = this.#device;
    const count = requests.length;
    const resultBytes = count * SELECT_RESULT_BYTES;
    const owned: GPUBuffer[] = [];
    const buffer = (size: number, usage: number, label: string) => {
      const b = device.createBuffer({ size, usage, label });
      owned.push(b);
      return b;
    };
    try {
      const t0 = now();
      const grid = dispatchGrid(count, device.limits.maxComputeWorkgroupsPerDimension);
      const requestBuffer = buffer(count * 4, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 'pcz-requests');
      const paramsBuffer = buffer(PARAMS_BYTES, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 'pcz-params');
      const diagBuffer = buffer(16, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-diag');
      const resultBuffer = buffer(resultBytes, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC, 'pcz-results');
      const resultStaging = buffer(resultBytes, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 'pcz-results-staging');
      device.queue.writeBuffer(requestBuffer, 0, new Uint8Array(requests.buffer, requests.byteOffset, requests.byteLength));
      device.queue.writeBuffer(paramsBuffer, 0, encodeParams(snapshot.nodeCount, tables, count, grid.gridWidth, 0) as Uint8Array<ArrayBuffer>);
      const bindGroup = device.createBindGroup({
        layout: this.#pipeline.getBindGroupLayout(0),
        entries: [
          { binding: SELECT_BINDINGS.nodes, resource: { buffer: snapshot.nodes as unknown as GPUBuffer } },
          { binding: SELECT_BINDINGS.edges, resource: { buffer: snapshot.edges as unknown as GPUBuffer } },
          { binding: SELECT_BINDINGS.tables, resource: { buffer: tables.buffer as unknown as GPUBuffer } },
          { binding: SELECT_BINDINGS.requests, resource: { buffer: requestBuffer } },
          { binding: SELECT_BINDINGS.params, resource: { buffer: paramsBuffer } },
          { binding: SELECT_BINDINGS.diag, resource: { buffer: diagBuffer } },
          { binding: SELECT_BINDINGS.results, resource: { buffer: resultBuffer } },
        ],
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass({ timestampWrites: { querySet: this.#querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
      pass.setPipeline(this.#pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(grid.gridWidth, grid.gridHeight, 1);
      pass.end();
      encoder.copyBufferToBuffer(resultBuffer, 0, resultStaging, 0, resultBytes);
      encoder.resolveQuerySet(this.#querySet, 0, 2, this.#resolve, 0);
      encoder.copyBufferToBuffer(this.#resolve, 0, this.#resolveStaging, 0, 16);
      device.queue.submit([encoder.finish()]);
      const t1 = now();
      await device.queue.onSubmittedWorkDone();
      const t2 = now();
      await resultStaging.mapAsync(MAP_MODE_READ, 0, resultBytes);
      const bytes = resultStaging.getMappedRange(0, resultBytes).slice(0);
      resultStaging.unmap();
      const t3 = now();
      const results = decodeResults(bytes, count);
      const t4 = now();
      // Outside the timed phases: read the two timestamps
      await this.#resolveStaging.mapAsync(MAP_MODE_READ);
      const ts = new BigUint64Array(this.#resolveStaging.getMappedRange().slice(0));
      this.#resolveStaging.unmap();
      const kernelMs = Number(ts[1]! - ts[0]!) / 1e6;
      return {
        sample: { encodeSubmitMs: t1 - t0, submitToDoneMs: t2 - t1, kernelMs, readbackMs: t3 - t2, decodeMs: t4 - t3, totalMs: t4 - t0 },
        results,
      };
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  destroy(): void {
    this.#querySet.destroy();
    this.#resolve.destroy();
    this.#resolveStaging.destroy();
  }
}

// ---- Workloads: §10's 800-simulation snapshots ----

interface Workload {
  readonly name: string;
  readonly view: TreeView;
  readonly tree: IndexedTree;
  readonly expanded: readonly number[];
}

async function buildWorkloads(): Promise<Workload[]> {
  const growth = { puct: OPTIONS };
  // W2: the first of the G5 seeded random positions (seed 2026) that is at least 30 plies deep with at least 35 legal moves
  // (The 218-move position is not used: it has a mate in one, so 800 simulations revisit one terminal child and the snapshot has 2 nodes)
  const midgame = randomPositions(2026, 50, 60).find((s) => s.history().length >= 30 && s.legalMoveIds().length >= 35);
  if (midgame === undefined) throw new Error('No seeded midgame position met the W2 criteria');
  const specs: [string, ChessState, number][] = [
    ['W1 initial position, hash evaluator, 800 simulations', ChessState.initial(), 5],
    [`W2 seeded midgame (${midgame.history().length} plies, ${midgame.legalMoveIds().length} legal moves), hash evaluator, 800 simulations`, midgame, 7],
  ];
  const out: Workload[] = [];
  for (const [name, root, seed] of specs) {
    const view = await searchTree(root, hashEvaluator(seed), 800, growth);
    const tree = serializeTree(view);
    const expanded: number[] = [];
    for (let i = 0; i < tree.nodeCount; i++) if (readNodeField(tree, i, NODE.kind) === NODE_KIND_EXPANDED) expanded.push(i);
    // §10 calls for 800-node snapshots; a tree that collapsed onto terminal children would make every request hit a handful of nodes
    if (expanded.length < 700) throw new Error(`${name}: only ${expanded.length} expanded nodes of ${tree.nodeCount}; the workload is degenerate`);
    out.push({ name, view, tree, expanded });
  }
  return out;
}

function requestsFor(w: Workload, size: number): Uint32Array {
  const rng = createRng(REQUEST_SEED + size);
  const out = new Uint32Array(size);
  for (let i = 0; i < size; i++) out[i] = w.expanded[Math.floor(rng() * w.expanded.length)]!;
  return out;
}

const sameResults = (a: readonly GpuSelectionResult[], b: readonly GpuSelectionResult[]): boolean =>
  a.length === b.length && a.every((x, i) => JSON.stringify(x) === JSON.stringify(b[i]));

// ---- The run ----

let bench: BenchDevice | null = null;
let setupError: unknown = null;
let selector: GpuSelector | null = null;
const report: Record<string, unknown> = {};
const workloadReports: Record<string, unknown>[] = [];

beforeAll(async () => {
  try {
    const dawn = await loadDawn();
    bench = await acquireBenchDevice(dawn);
  } catch (error) {
    setupError = error;
  }
});

afterAll(async () => {
  selector?.dispose();
  bench?.device.destroy();
  if (OUT_DIR === undefined || ADAPTER === undefined) return;
  interface Fs {
    mkdirSync(path: string, options: { recursive: true }): void;
    writeFileSync(path: string, data: string): void;
  }
  const fs = (await import('node:' + 'fs')) as Fs;
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const slug = ADAPTER.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '');
  fs.writeFileSync(`${OUT_DIR}/${slug}.json`, JSON.stringify({ ...report, workloads: workloadReports }, null, 2));
});

const ctx = (): BenchDevice => {
  if (setupError !== null) throw setupError;
  if (bench === null) throw new Error('Bench device is not ready');
  return bench;
};

describe(`P5 selection benchmark on ${ADAPTER ?? '(no adapter set)'}`, () => {
  it('records adapter identity, runtime and device limits', () => {
    const { adapter, device, acquireMs } = ctx();
    const info = adapter.info;
    const proc = (globalThis as { process?: { version: string; versions: Record<string, string>; platform: string; arch: string } }).process;
    const limitKeys = [
      'maxStorageBufferBindingSize', 'maxBufferSize', 'maxComputeWorkgroupsPerDimension', 'maxComputeInvocationsPerWorkgroup',
      'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupStorageSize', 'maxStorageBuffersPerShaderStage', 'maxUniformBufferBindingSize',
    ] as const;
    report['adapter'] = { requested: ADAPTER, vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description };
    report['runtime'] = {
      node: proc?.version,
      v8: proc?.versions['v8'],
      platform: `${proc?.platform}-${proc?.arch}`,
      webgpu: 'dawn.node (npm webgpu 0.6.2), no browser',
      deviceFeatures: [...device.features].sort(),
      dawnToggles: ['disable-dawn-features=timestamp_quantization'],
    };
    report['limits'] = {
      device: Object.fromEntries(limitKeys.map((k) => [k, device.limits[k]])),
      adapterMaxima: Object.fromEntries(limitKeys.map((k) => [k, adapter.limits[k]])),
    };
    report['deviceAcquireMs'] = acquireMs;
    report['method'] = {
      smoke: SMOKE,
      batchSizes: BATCH_SIZES,
      requestSeed: REQUEST_SEED,
      orderSeed: ORDER_SEED,
      orderSeedRule: 'ORDER_SEED + 100003 * workloadIndex + batchSize; Fisher-Yates with createRng (test/helpers/bench-order.ts)',
      methods: METHODS,
      cpuBaselines: {
        cpuReference: 'Stage 1 selectPuctAction per request: per-call option and edge validation, duplicate-action set, prior-sum check, explorationCoefficient and sqrt per call, frozen per-edge score objects',
        cpuLean: 'test/helpers/lean-select.ts: exact integer visit sum, f64 q/u/score with Stage 1 grouping, argmax by (score, prior, move key); C and sqrt tables precomputed with the Stage 1 functions; no validation or allocation per request',
      },
      schedule: Object.fromEntries(BATCH_SIZES.map((b) => [b, schedule(b)])),
      uploadSchedule: UPLOAD_SCHEDULE,
      pipelineReps: PIPELINE_REPS,
      options: 'Table 1 dynamic schedule (PMCTS_V4_TABLE1_PUCT), unvisitedValue 0',
      timer: 'performance.now() for host phases; timestamp-query begin/end of the compute pass for kernel time',
    };
    expect(info.vendor).not.toBe('');
  });

  it('pipeline initialization: GpuSelector.create, cold then warm', async () => {
    const { like } = ctx();
    const samples: number[] = [];
    let firstSelectMs = 0;
    for (let i = 0; i <= PIPELINE_REPS; i++) {
      const t0 = now();
      const s = await GpuSelector.create(like);
      samples.push(now() - t0);
      if (i === 0) {
        // The first dispatch of a fresh process, on a one-node snapshot: includes any lazy driver work
        const tree = serializeTree({ kind: 'expanded', edges: [{ action: 'e2e4' as never, prior: 1, visits: 0, totalValue: 0, child: null }] });
        const snap = await uploadSnapshot(like, tree);
        const tab = await uploadSelectionTables(like, buildSelectionTables(OPTIONS, 1));
        const t1 = now();
        const r = await s.select(snap, tab, [0]);
        firstSelectMs = now() - t1;
        expect(r.results[0]!.status).toBe(0);
        snap.destroy();
        tab.destroy();
      }
      if (i === PIPELINE_REPS) selector = s;
      else s.dispose();
    }
    report['pipelineInit'] = { coldMs: samples[0], warm: summarize(samples.slice(1)), firstSelectAfterColdCreateMs: firstSelectMs };
  });

  it('serialization, upload, CPU selection, and GPU selection on identical requests', async () => {
    const { device, like } = ctx();
    const sel = selector!;
    const instrumented = new InstrumentedDispatch(device);
    try {
      for (const [workloadIndex, w] of (await buildWorkloads()).entries()) {
        // Snapshot serialization, table build, upload (each repetition uploads fresh buffers, then destroys them)
        const tableLength = w.tree.maxVisitSum + 1;
        const serialize: number[] = [];
        const tablesBuild: number[] = [];
        const uploadHost: number[] = [];
        const uploadIdle: number[] = [];
        for (let i = 0; i < UPLOAD_SCHEDULE.warmup + UPLOAD_SCHEDULE.reps; i++) {
          if (i === UPLOAD_SCHEDULE.warmup) gc();
          const t0 = now();
          const tree = serializeTree(w.view);
          const t1 = now();
          const tbl = buildSelectionTables(OPTIONS, tableLength);
          const t2 = now();
          const snap = await uploadSnapshot(like, tree);
          const gtab = await uploadSelectionTables(like, tbl);
          const t3 = now();
          await device.queue.onSubmittedWorkDone();
          const t4 = now();
          snap.destroy();
          gtab.destroy();
          if (i >= UPLOAD_SCHEDULE.warmup) {
            serialize.push(t1 - t0);
            tablesBuild.push(t2 - t1);
            uploadHost.push(t3 - t2);
            uploadIdle.push(t4 - t2);
          }
        }

        // Resident snapshot for the selection measurements
        const tables: SelectionTables = buildSelectionTables(OPTIONS, tableLength);
        const snapshot = await uploadSnapshot(like, w.tree);
        const gpuTables = await uploadSelectionTables(like, tables);
        const edgesByNode = new Map<number, readonly ActionEdge[]>(w.expanded.map((n) => [n, nodeActionEdges(w.tree, n)]));
        const lean = buildLeanTree(w.tree, OPTIONS, tableLength);
        const analyses = new Map<number, NodeAnalysis>();
        const batches: Record<string, unknown>[] = [];
        try {
          for (const size of BATCH_SIZES) {
            const requests = requestsFor(w, size);
            const plan = schedule(size);
            const requestEdges = Array.from(requests, (n) => edgesByNode.get(n)!);
            const edgeTotal = requestEdges.reduce((a, e) => a + e.length, 0);

            // Every repetition runs the four measurements once, in a seeded rotated order; warm-up repetitions are rotated too
            const cpuPicks = new Int32Array(size);
            const leanPicks = new Int32Array(size);
            const cpu: number[] = [];
            const cpuLean: number[] = [];
            const e2e: number[] = [];
            const phases: PhaseSample[] = [];
            let e2eResults: readonly GpuSelectionResult[] = [];
            let phaseResults: GpuSelectionResult[] = [];
            const orderSeed = ORDER_SEED + 100_003 * workloadIndex + size;
            const orders = measurementOrders(orderSeed, plan.warmup + plan.reps, METHODS);
            for (let i = 0; i < orders.length; i++) {
              if (i === plan.warmup) gc();
              const measured = i >= plan.warmup;
              for (const method of orders[i]!) {
                if (method === 'cpuReference') {
                  // Stage 1 selectPuctAction per request, validation included
                  const t0 = now();
                  for (let r = 0; r < size; r++) cpuPicks[r] = selectPuctAction(requestEdges[r]!, OPTIONS).index;
                  const t = now() - t0;
                  if (measured) cpu.push(t);
                } else if (method === 'cpuLean') {
                  // Only the kernel's per-request work, in f64
                  const t0 = now();
                  for (let r = 0; r < size; r++) leanPicks[r] = leanSelect(lean, requests[r]!);
                  const t = now() - t0;
                  if (measured) cpuLean.push(t);
                } else if (method === 'gpuEndToEnd') {
                  // The production host path, unchanged
                  const t0 = now();
                  const batch = await sel.select(snapshot, gpuTables, requests);
                  const t = now() - t0;
                  e2eResults = batch.results;
                  if (measured) e2e.push(t);
                } else {
                  // The instrumented replica
                  const { sample, results } = await instrumented.run(snapshot, gpuTables, requests);
                  if (measured) phases.push(sample);
                  phaseResults = results;
                }
              }
            }

            // Correctness of what was timed: the lean pick equals Stage 1's on every request,
            // both GPU paths agree bit for bit, and every GPU result is classified by the P4 rule
            let leanMismatch = -1;
            for (let r = 0; r < size && leanMismatch < 0; r++) if (leanPicks[r] !== cpuPicks[r]) leanMismatch = r;
            expect(leanMismatch, `${w.name}, batch ${size}: lean and Stage 1 picks differ at request ${leanMismatch}`).toBe(-1);
            expect(sameResults(phaseResults, e2eResults), `${w.name}, batch ${size}: instrumented and production results differ`).toBe(true);
            const stats = new EquivalenceStats();
            let cpuAgree = 0;
            requests.forEach((node, r) => {
              let a = analyses.get(node);
              if (a === undefined) {
                a = analyzeNode(w.tree, tables, node);
                analyses.set(node, a);
              }
              stats.add(compareResult(a, e2eResults[r]!));
              if (cpuPicks[r] === e2eResults[r]!.localIndex) cpuAgree++;
            });
            expect(stats.failures.map((f) => `${w.name} node ${f.node}: ${f.detail}`)).toEqual([]);

            const cpuS = summarize(cpu);
            const leanS = summarize(cpuLean);
            const e2eS = summarize(e2e);
            const phase = (k: keyof PhaseSample) => summarize(phases.map((p) => p[k]));
            batches.push({
              size,
              warmup: plan.warmup,
              reps: plan.reps,
              meanEdgesPerRequest: edgeTotal / size,
              cpuMs: cpuS,
              cpuLeanMs: leanS,
              gpuEndToEndMs: e2eS,
              gpuPhasesMs: {
                encodeSubmit: phase('encodeSubmitMs'),
                submitToDone: phase('submitToDoneMs'),
                kernelTimestamp: phase('kernelMs'),
                readback: phase('readbackMs'),
                decode: phase('decodeMs'),
                total: phase('totalMs'),
              },
              throughputRequestsPerSec: { cpu: size / (cpuS.median / 1e3), cpuLean: size / (leanS.median / 1e3), gpuEndToEnd: size / (e2eS.median / 1e3), gpuKernelOnly: size / (phase('kernelMs').median / 1e3) },
              perRequestUs: { cpu: (1e3 * cpuS.median) / size, cpuLean: (1e3 * leanS.median) / size, gpuEndToEnd: (1e3 * e2eS.median) / size, gpuKernelOnly: (1e3 * phase('kernelMs').median) / size },
              gpuOverCpuMedianRatio: e2eS.median / cpuS.median,
              medianRatios: { cpuReferenceOverGpuEndToEnd: cpuS.median / e2eS.median, cpuLeanOverGpuEndToEnd: leanS.median / e2eS.median, cpuReferenceOverCpuLean: cpuS.median / leanS.median },
              measurementOrder: { seed: orderSeed, warmupOrders: orders.slice(0, plan.warmup), measuredOrders: orders.slice(plan.warmup) },
              correctness: { ...(stats.toJSON() as object), cpuPickAgreement: cpuAgree, leanMatchesReference: true, instrumentedMatchesProduction: true },
            });

            // One-shot: serialize, build tables, upload, select this batch, destroy (no resident snapshot)
            const oneShot = await measure({ warmup: Math.min(3, plan.warmup), reps: Math.min(15, plan.reps) }, async () => {
              const t0 = now();
              const tree = serializeTree(w.view);
              const tbl = buildSelectionTables(OPTIONS, tableLength);
              const snap = await uploadSnapshot(like, tree);
              const gtab = await uploadSelectionTables(like, tbl);
              await sel.select(snap, gtab, requests);
              const t = now() - t0;
              snap.destroy();
              gtab.destroy();
              return t;
            });
            (batches[batches.length - 1] as Record<string, unknown>)['gpuOneShotIncludingUploadMs'] = summarize(oneShot);
          }
        } finally {
          snapshot.destroy();
          gpuTables.destroy();
        }

        workloadReports.push({
          name: w.name,
          options: 'Table 1, unvisited 0',
          nodes: w.tree.nodeCount,
          expandedNodes: w.expanded.length,
          edges: w.tree.edgeCount,
          maxEdgeCount: w.tree.maxEdgeCount,
          maxVisitSum: w.tree.maxVisitSum,
          snapshotBytes: { nodes: w.tree.nodeBytes.byteLength, edges: w.tree.edgeBytes.byteLength, tables: tables.packed.byteLength },
          snapshotMs: { serialize: summarize(serialize), tablesBuild: summarize(tablesBuild), uploadHost: summarize(uploadHost), uploadUntilQueueIdle: summarize(uploadIdle) },
          batches,
        });
      }
    } finally {
      instrumented.destroy();
    }
  });
});
