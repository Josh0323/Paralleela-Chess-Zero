/**
 * Phase A evaluation with live Lc0 inference: SerialMcts, BatchedMcts and GpuBatchedMcts (docs/MILESTONE3_PHASE_A_EVALUATION.md)
 *
 * Run through `node scripts/eval-phase-a.mjs`, which starts one process per mode and run. PCZ_EVAL_MODE selects:
 * - 'validate' Correctness with the real evaluator:
 *     (a) live GpuBatchedMcts searches: invariants after every batch, simulation accounting, legal root move, evaluator inputs
 *         (no terminal state, batch ≤ B, one call per batch with evaluated leaves), every GPU round checked against the f64
 *         oracle (Lemma A), protocol counts, and resource cleanup (arena destroyed after dispose);
 *     (b) deterministic replay equivalence: BatchedMcts records every Lc0 evaluation it requests; GpuBatchedMcts and a second
 *         BatchedMcts then replay that table, and must give identical describe(), evaluator calls and BatchTraces; any state
 *         the GPU search requests that BatchedMcts never did throws;
 *     (c) live comparison: BatchedMcts and GpuBatchedMcts each run on live inference. Lc0 on DirectML is not assumed to be
 *         bit-identical across batch shapes, so only the greedy move and root visit distributions are compared, not asserted
 * - 'time' End-to-end timing: per root, SerialMcts (B = 1), BatchedMcts and GpuBatchedMcts at each B, in rotated order, with
 *   warm-up searches and gc() before each measured search
 *
 * Inference: the Step 0 model (pinned SHA-256, verified by the runner) and ORT options (DirectML, device 1). The DirectML
 * batch-order effect of docs/benchmarks/README.md applies: a session is fast only for the first batch size it runs. Each
 * process therefore creates one session per batch size (1, 16, 64), and warms it with one inference at that size before any
 * search. BatchedMcts and GpuBatchedMcts at the same B share the same session, so they see identical inference conditions.
 * Nothing in the inference engine is changed.
 *
 * Environment: PCZ_EVAL_MODE, PCZ_EVAL_RUN, PCZ_EVAL_OUT, PCZ_EVAL_ROOTS, PCZ_EVAL_NODES, PCZ_EVAL_BATCHES, PCZ_EVAL_WARMUP,
 * PCZ_EVAL_REPS, PCZ_MCTS_MODEL, PCZ_MCTS_ORT_OPTIONS, PCZ_GPU_ADAPTER, PCZ_GPU_BACKEND
 */

import { describe, expect, it } from 'vitest';

import {
  BatchedMcts,
  ChessState,
  LC0_INPUT_SIZE,
  Lc0Evaluator,
  PMCTS_V4_TABLE1_PUCT,
  SerialMcts,
  createOrtNetwork,
  type Evaluation,
  type Evaluator,
  type Lc0Network,
  type OrtSessionLike,
  type OrtTensorConstructor,
  type PuctOptions,
} from '../../src/index.js';
import { GpuBatchedMcts, gpuBatchedArena, gpuBatchedTreeAccess, type GpuBatchedMctsTestHooks } from '../../src/gpu/gpu-batched.js';
import type { GpuDeviceLike } from '../../src/gpu/device.js';
import { batchedTreeAccess, type BatchTrace } from '../../src/mcts/batched.js';
import { checkTree } from '../../src/mcts/invariants.js';
import { treeAccess } from '../../src/mcts/serial.js';
import { checkRound } from '../helpers/descent-reference.js';
import { DESCENT_ROOTS } from '../helpers/descent-workloads.js';
import { recordThroughEvaluator, replayEvaluator, stateKey } from '../helpers/timing-evaluator.js';
import { acquire, loadDawn } from '../gpu/harness.js';

// ---- Environment ----

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const MODE = env['PCZ_EVAL_MODE'] ?? 'validate';
const RUN = Number(env['PCZ_EVAL_RUN'] ?? '0');
const OUT = env['PCZ_EVAL_OUT'];
const list = (name: string, fallback: string[]) => (env[name]?.trim() ? env[name]!.split(',').map((s) => s.trim()) : fallback);
const ROOT_NAMES = list('PCZ_EVAL_ROOTS', ['start', 'seeded-midgame']);
const NODES = Number(env['PCZ_EVAL_NODES'] ?? '800');
const BATCHES = list('PCZ_EVAL_BATCHES', ['16', '64']).map(Number);
const WARMUP = Number(env['PCZ_EVAL_WARMUP'] ?? '1');
const REPS = Number(env['PCZ_EVAL_REPS'] ?? '5');
const PUCT: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

interface NodeFs {
  writeFileSync(path: string, data: string): void;
  mkdirSync(path: string, options: { recursive: boolean }): void;
}
const fs = (await import('node:' + 'fs')) as NodeFs;
const now = (): number => performance.now();
const gc = (globalThis as { gc?: () => void }).gc ?? (() => {});

const ROOTS = ROOT_NAMES.map((name) => {
  const found = DESCENT_ROOTS.find(([n]) => n === name);
  if (found === undefined) throw new Error(`Unknown root ${name}`);
  return found;
});

// ---- Inference: one DirectML session per batch size, warmed at that size ----

interface OrtNode {
  readonly InferenceSession: { create(path: string, options?: unknown): Promise<OrtSessionLike> };
  readonly Tensor: OrtTensorConstructor;
}

async function sessions(sizes: readonly number[]): Promise<Map<number, { network: Lc0Network; evaluator: Evaluator }>> {
  const model = env['PCZ_MCTS_MODEL'];
  if (model === undefined) throw new Error('PCZ_MCTS_MODEL is not set; run through scripts/eval-phase-a.mjs, which verifies the model');
  const options = JSON.parse(env['PCZ_MCTS_ORT_OPTIONS'] ?? '{}') as unknown;
  const ort = (await import('onnxruntime-' + 'node')) as OrtNode;
  const out = new Map<number, { network: Lc0Network; evaluator: Evaluator }>();
  for (const size of [...new Set(sizes)]) {
    const network = createOrtNetwork(await ort.InferenceSession.create(model, options), ort.Tensor);
    // The first inference of a DirectML session fixes the batch size it is fast for (docs/benchmarks/README.md)
    await network.run(new Float32Array(size * LC0_INPUT_SIZE), size);
    out.set(size, { network, evaluator: new Lc0Evaluator(network) });
  }
  return out;
}

/** Times and checks every evaluator call: inputs are non-terminal, at most maxBatch per call */
function instrumented(inner: Evaluator, maxBatch: number) {
  const stats = { calls: 0, states: 0, ms: 0, sizes: new Map<number, number>(), problems: [] as string[], keys: [] as string[][] };
  const evaluator: Evaluator = {
    async evaluate(states) {
      if (states.length === 0 || states.length > maxBatch) stats.problems.push(`call of ${states.length} states, batch ${maxBatch}`);
      for (const s of states) if (s.isTerminal()) stats.problems.push(`terminal state sent to the evaluator: ${s.fen()}`);
      stats.keys.push(states.map(stateKey));
      const t0 = now();
      const result = await inner.evaluate(states);
      stats.ms += now() - t0;
      stats.calls++;
      stats.states += states.length;
      stats.sizes.set(states.length, (stats.sizes.get(states.length) ?? 0) + 1);
      return result;
    },
    async dispose() {},
  };
  return { evaluator, stats };
}

type Method = 'serial' | 'batched' | 'gpu';

interface SearchResult {
  readonly method: Method;
  readonly batchSize: number;
  readonly createMs: number;
  readonly loopMs: number;
  readonly totalMs: number;
  readonly simulations: number;
  readonly batches: number;
  readonly evaluatorCalls: number;
  readonly evaluatedStates: number;
  readonly evaluatorMs: number;
  readonly gpuRoundMs: number | null;
  readonly gpuRounds: number | null;
  readonly protocol: Record<string, number> | null;
  readonly greedyAction: string;
  readonly rootVisits: Record<string, number>;
  readonly traces: readonly BatchTrace[];
  readonly problems: readonly string[];
}

let device: GpuDeviceLike | null = null;
async function gpuDevice(): Promise<GpuDeviceLike> {
  if (device === null) device = (await acquire(await loadDawn())).device;
  return device;
}

async function runSearch(method: Method, root: ChessState, batchSize: number, evaluator: Evaluator, options: { check?: boolean; hooks?: GpuBatchedMctsTestHooks } = {}): Promise<SearchResult> {
  const probe = instrumented(evaluator, method === 'serial' ? 1 : batchSize);
  const problems: string[] = [];
  let gpuRoundMs = 0;
  let gpuRounds = 0;
  let roundStart = 0;
  const hooks: GpuBatchedMctsTestHooks = {
    ...options.hooks,
    beforeRound: async (info) => {
      await options.hooks?.beforeRound?.(info);
      roundStart = now();
    },
    afterRound: async (info, round) => {
      gpuRoundMs += now() - roundStart;
      gpuRounds++;
      await options.hooks?.afterRound?.(info, round);
    },
  };
  const traces: BatchTrace[] = [];
  const t0 = now();
  let search: SerialMcts | BatchedMcts | GpuBatchedMcts;
  if (method === 'serial') search = await SerialMcts.create(root, probe.evaluator, { puct: PUCT });
  else if (method === 'batched') search = await BatchedMcts.create(root, probe.evaluator, { puct: PUCT, batchSize });
  else search = await GpuBatchedMcts.create(root, probe.evaluator, { puct: PUCT, batchSize }, { device: await gpuDevice() }, hooks);
  const t1 = now();
  try {
    if (search instanceof SerialMcts) {
      for (let i = 0; i < NODES; i++) {
        await search.runSimulation();
        if (options.check === true) {
          const { root: r, simulations } = treeAccess(search);
          checkTree(r, simulations);
        }
      }
    } else {
      while (search.simulations < NODES) {
        const trace = await search.runBatch(NODES - search.simulations);
        traces.push(trace);
        if (options.check === true) {
          const { root: r, simulations } = search instanceof GpuBatchedMcts ? gpuBatchedTreeAccess(search) : batchedTreeAccess(search);
          checkTree(r, simulations);
        }
      }
    }
  } finally {
    if (search instanceof GpuBatchedMcts) search.dispose();
  }
  const t2 = now();
  const view = search.describe();
  const greedy = search.greedyAction();
  if (search.simulations !== NODES) problems.push(`simulations ${search.simulations}, expected ${NODES}`);
  const rootVisitSum = view.edges.reduce((s, e) => s + e.visits, 0);
  if (rootVisitSum !== NODES) problems.push(`root visits sum to ${rootVisitSum}, expected ${NODES}`);
  if (!root.legalMoveIds().includes(greedy)) problems.push(`greedy action ${greedy} is not legal at the root`);
  // One evaluator call per batch with evaluated leaves, of exactly that many states (root evaluation is the first call)
  if (method !== 'serial') {
    const expected = traces.filter((t) => t.evaluated > 0).map((t) => t.evaluated);
    const actual = probe.stats.keys.slice(1).map((k) => k.length);
    if (JSON.stringify(expected) !== JSON.stringify(actual)) problems.push('evaluator calls do not match the BatchTraces');
  }
  if (search instanceof GpuBatchedMcts && !gpuBatchedArena(search).destroyed) problems.push('arena not destroyed after dispose');
  return {
    method,
    batchSize: method === 'serial' ? 1 : batchSize,
    createMs: t1 - t0,
    loopMs: t2 - t1,
    totalMs: t2 - t0,
    simulations: search.simulations,
    batches: method === 'serial' ? NODES : traces.length,
    evaluatorCalls: probe.stats.calls,
    evaluatedStates: probe.stats.states,
    evaluatorMs: probe.stats.ms,
    gpuRoundMs: method === 'gpu' ? gpuRoundMs : null,
    gpuRounds: method === 'gpu' ? gpuRounds : null,
    protocol: search instanceof GpuBatchedMcts ? { ...search.protocolCounts } : null,
    greedyAction: greedy,
    rootVisits: Object.fromEntries(view.edges.map((e) => [e.action, e.visits])),
    traces,
    problems: [...problems, ...probe.stats.problems],
  };
}

const visitL1 = (a: Record<string, number>, b: Record<string, number>) =>
  Object.keys({ ...a, ...b }).reduce((s, k) => s + Math.abs((a[k] ?? 0) - (b[k] ?? 0)), 0) / NODES;

function write(name: string, data: unknown): void {
  if (OUT === undefined) return;
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(`${OUT}/${name}.json`, JSON.stringify(data, null, 1));
}

// ---- Modes ----

describe.runIf(MODE === 'validate')('Phase A live validation', () => {
  it('runs complete live GpuBatchedMcts searches, replay-equivalent to BatchedMcts', async () => {
    const pool = await sessions(BATCHES);
    const results: Record<string, unknown>[] = [];
    const failures: string[] = [];
    for (const [rootName, root] of ROOTS) {
      for (const batchSize of BATCHES) {
        const key = `${rootName}|B${batchSize}|N${NODES}`;
        const live = pool.get(batchSize)!.evaluator;

        // (a) live GPU search, every round checked against the f64 oracle
        const roundFailures: string[] = [];
        let strict = true;
        const gpuLive = await runSearch('gpu', root, batchSize, live, {
          check: true,
          hooks: {
            afterRound: (info, round) => {
              const c = checkRound({ root: info.root, virtual: info.virtual, options: info.options, tables: info.selection, mirror: info.mirror, round, prefix: info.prefix });
              roundFailures.push(...c.failures);
              strict &&= c.strict;
            },
          },
        });

        // (b) deterministic replay: BatchedMcts records, then both searches replay the same table
        const table = new Map<string, Evaluation>();
        const recorded = await runSearch('batched', root, batchSize, recordThroughEvaluator(live, table));
        const batchedReplay = await runSearch('batched', root, batchSize, replayEvaluator(table));
        let gpuReplay: SearchResult | null = null;
        let replayError: string | null = null;
        try {
          gpuReplay = await runSearch('gpu', root, batchSize, replayEvaluator(table), { check: true });
        } catch (error) {
          replayError = (error as Error).message;
        }
        const replayEqual =
          gpuReplay !== null &&
          JSON.stringify(gpuReplay.traces) === JSON.stringify(batchedReplay.traces) &&
          JSON.stringify(gpuReplay.rootVisits) === JSON.stringify(batchedReplay.rootVisits) &&
          gpuReplay.greedyAction === batchedReplay.greedyAction;

        // (c) live BatchedMcts on the same session, compared with the live GPU search (not asserted)
        const batchedLive = await runSearch('batched', root, batchSize, live, { check: true });

        const problems = [...gpuLive.problems, ...roundFailures.slice(0, 5), ...batchedLive.problems, ...(gpuReplay?.problems ?? []), ...(replayError === null ? [] : [`replay: ${replayError}`])];
        if (!strict) problems.push('a live GPU round was not STRICT');
        if (!replayEqual) problems.push('GpuBatchedMcts and BatchedMcts differ under the same recorded evaluations');
        if (problems.length > 0) failures.push(`${key}: ${problems.slice(0, 5).join('; ')}`);
        results.push({
          config: key,
          live: { gpu: summary(gpuLive), batched: summary(batchedLive), sameGreedy: gpuLive.greedyAction === batchedLive.greedyAction, rootVisitL1: visitL1(gpuLive.rootVisits, batchedLive.rootVisits) },
          replay: { recordedStates: table.size, recordingGreedy: recorded.greedyAction, equal: replayEqual, gpu: gpuReplay === null ? null : summary(gpuReplay), error: replayError },
          roundChecksStrict: strict,
          problems,
        });
      }
    }
    // Serial search with live inference, invariants checked after every simulation
    const s1 = (await sessions([1])).get(1)!;
    const serialResults = [];
    for (const [rootName, root] of ROOTS) {
      const r = await runSearch('serial', root, 1, s1.evaluator, { check: true });
      if (r.problems.length > 0) failures.push(`${rootName}|serial: ${r.problems.slice(0, 3).join('; ')}`);
      serialResults.push({ root: rootName, ...summary(r) });
    }
    write('validate', { run: RUN, nodes: NODES, results, serial: serialResults, failures });
    device?.destroy();
    expect(failures).toEqual([]);
  });
});

function summary(r: SearchResult) {
  const { traces: _traces, rootVisits, ...rest } = r;
  const top = Object.entries(rootVisits).sort((a, b) => b[1] - a[1]).slice(0, 5);
  return { ...rest, rootTop5: top };
}

describe.runIf(MODE === 'time')('Phase A live timing', () => {
  it('times SerialMcts, BatchedMcts and GpuBatchedMcts end to end', async () => {
    const pool = await sessions([1, ...BATCHES]);
    await gpuDevice();
    const methods: { method: Method; batchSize: number }[] = [{ method: 'serial', batchSize: 1 }, ...BATCHES.flatMap((b) => [{ method: 'batched' as const, batchSize: b }, { method: 'gpu' as const, batchSize: b }])];
    const records: Record<string, unknown>[] = [];
    for (const [rootName, root] of ROOTS) {
      for (let rep = -WARMUP; rep < REPS; rep++) {
        // Rotated order per repetition and run, so no method is always first or last
        const shift = (rep + WARMUP + RUN) % methods.length;
        const order = methods.map((_, i) => methods[(i + shift) % methods.length]!);
        for (const m of order) {
          gc();
          const r = await runSearch(m.method, root, m.batchSize, pool.get(m.batchSize)!.evaluator);
          if (rep >= 0) records.push({ root: rootName, rep, run: RUN, ...summary(r) });
          if (r.problems.length > 0) throw new Error(`${rootName} ${m.method} B${m.batchSize}: ${r.problems.join('; ')}`);
        }
      }
    }
    write(`time-run${RUN}`, { run: RUN, nodes: NODES, warmup: WARMUP, reps: REPS, records });
    device?.destroy();
    expect(records.length).toBe(ROOTS.length * REPS * methods.length);
  });
});
