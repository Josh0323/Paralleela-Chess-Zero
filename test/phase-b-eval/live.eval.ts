/**
 * Phase B evaluation with live Lc0 inference: ParticleMcts with the CPU selector and with GpuParticleSelector
 * (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md; harness conventions from test/phase-a-eval/live.eval.ts, which is not changed)
 *
 * Run through `node scripts/eval-phase-b.mjs`, which starts one process per mode and run. PCZ_EVAL_MODE selects:
 * - 'validate' Correctness with the real evaluator, per (root, N):
 *     (a) live CPU-selected and GPU-selected searches: assertIterationTrace and assertParticleTree after every iteration, particle
 *         accounting, legal root move, finite and normalized root policies, finite node statistics, exact terminal values,
 *         evaluator inputs (nonterminal, distinct, ≤ N per call, one call per iteration with evaluated leaves, sized as the trace),
 *         budget exhaustion, and GPU resource cleanup (select after destroy() throws 'disposed');
 *     (b) deterministic replay equivalence: the live CPU search records every Lc0 evaluation it requests; CPU-selected and
 *         GPU-selected searches then replay that table, and all three must give identical describe(), traces, rootOutput() and
 *         evaluator call sequences; a state the replay never recorded throws;
 *     (c) live comparison: the live CPU and GPU searches are compared (move, tree equality), not asserted, because live DirectML
 *         inference is not assumed bit-identical across runs
 * - 'time' Paired end-to-end timing: per (root, N), the CPU-selected and GPU-selected searches in an order alternated per repetition
 *   and run, sharing one inference session, with warm-up repetitions and gc() before each measured search
 * - 'dml-probe' DirectML batch-shape check: per N, a fresh session warmed at N, then timed runs at N and at smaller sizes
 *
 * Inference: the pinned Step 0 model and ORT options (DirectML), exactly as Phase A. A DirectML session is fast only for the first
 * batch size it runs (docs/benchmarks/README.md), and PMCTS calls the evaluator with a varying number k ≤ N of unique leaves. With
 * PCZ_EVAL_SHAPE=padded (default) the harness pads every network call to the session's warmed size N with zero planes and discards
 * the padded outputs, so every call runs at the shape the session was warmed for; the evaluator still receives exactly k results.
 * PCZ_EVAL_SHAPE=exact runs k as is (Phase A behaviour). Nothing in the inference engine or the search is changed.
 *
 * Environment: PCZ_EVAL_MODE, PCZ_EVAL_RUN, PCZ_EVAL_OUT, PCZ_EVAL_ROOTS, PCZ_EVAL_PARTICLES, PCZ_EVAL_TRAJECTORIES, PCZ_EVAL_SEED,
 * PCZ_EVAL_WARMUP, PCZ_EVAL_REPS, PCZ_EVAL_SHAPE, PCZ_MCTS_MODEL, PCZ_MCTS_ORT_OPTIONS, PCZ_GPU_ADAPTER, PCZ_GPU_BACKEND
 */

import { describe, expect, it } from 'vitest';

import { ChessState, LC0_INPUT_SIZE, Lc0Evaluator, createOrtNetwork, type Evaluation, type Evaluator, type Lc0Network, type OrtSessionLike, type OrtTensorConstructor } from '../../src/index.js';
import { LC0_POLICY_SIZE } from '../../src/engine/lc0/index.js';
import type { GpuDeviceLike } from '../../src/gpu/device.js';
import { GpuParticleError, GpuParticleSelector } from '../../src/gpu/particle-select.js';
import {
  ParticleMcts,
  PmctsError,
  assertIterationTrace,
  assertParticleTree,
  cpuSelector,
  particleCapacity,
  type IterationTrace,
  type ParticleSelector,
  type PmctsNodeView,
  type PmctsRootOutput,
} from '../../src/pmcts/index.js';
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
const PARTICLES = list('PCZ_EVAL_PARTICLES', ['16', '64', '256']).map(Number);
const TRAJECTORIES = Number(env['PCZ_EVAL_TRAJECTORIES'] ?? '4096');
const SEED = Number(env['PCZ_EVAL_SEED'] ?? '565');
const WARMUP = Number(env['PCZ_EVAL_WARMUP'] ?? '1');
const REPS = Number(env['PCZ_EVAL_REPS'] ?? '5');
const SHAPE = env['PCZ_EVAL_SHAPE'] ?? 'padded';
if (SHAPE !== 'padded' && SHAPE !== 'exact') throw new Error(`PCZ_EVAL_SHAPE must be padded or exact, received ${SHAPE}`);
for (const n of PARTICLES) {
  if (!Number.isSafeInteger(n) || n < 1 || TRAJECTORIES % n !== 0) throw new Error(`The nominal budget ${TRAJECTORIES} must be a multiple of N = ${n}`);
}

interface NodeFs {
  writeFileSync(path: string, data: string): void;
  mkdirSync(path: string, options: { recursive: boolean }): void;
}
const fs = (await import('node:' + 'fs')) as NodeFs;
const { isDeepStrictEqual } = (await import('node:' + 'util')) as { isDeepStrictEqual(a: unknown, b: unknown): boolean };
const now = (): number => performance.now();
const gc = (globalThis as { gc?: () => void }).gc ?? (() => {});

const ROOTS = ROOT_NAMES.map((name) => {
  const found = DESCENT_ROOTS.find(([n]) => n === name);
  if (found === undefined) throw new Error(`Unknown root ${name}`);
  return found;
});

// ---- Inference: one DirectML session per N, warmed at N ----

interface OrtNode {
  readonly InferenceSession: { create(path: string, options?: unknown): Promise<OrtSessionLike> };
  readonly Tensor: OrtTensorConstructor;
}

/** Counters for the network calls of one search (ORT run only, without encoding or priors) */
interface NetworkStats {
  calls: number;
  ms: number;
  positions: number;
  slots: number;
}

interface Session {
  readonly size: number;
  readonly raw: Lc0Network;
  readonly evaluator: Evaluator;
  stats: NetworkStats;
}

const freshStats = (): NetworkStats => ({ calls: 0, ms: 0, positions: 0, slots: 0 });

async function createRawNetwork(): Promise<Lc0Network> {
  const model = env['PCZ_MCTS_MODEL'];
  if (model === undefined) throw new Error('PCZ_MCTS_MODEL is not set; run through scripts/eval-phase-b.mjs, which verifies the model');
  const options = JSON.parse(env['PCZ_MCTS_ORT_OPTIONS'] ?? '{}') as unknown;
  const ort = (await import('onnxruntime-' + 'node')) as OrtNode;
  return createOrtNetwork(await ort.InferenceSession.create(model, options), ort.Tensor);
}

/** Times every network call and, in 'padded' mode, runs it at the warmed size with zero planes after the real positions */
function shapedNetwork(session: { size: number; stats: NetworkStats }, raw: Lc0Network): Lc0Network {
  return {
    async run(planes, batch) {
      if (batch < 1 || batch > session.size) throw new Error(`network call of ${batch} positions on a session of size ${session.size}`);
      const slots = SHAPE === 'padded' ? session.size : batch;
      let input = planes;
      if (slots !== batch) {
        input = new Float32Array(slots * LC0_INPUT_SIZE);
        input.set(planes.subarray(0, batch * LC0_INPUT_SIZE));
      }
      const t0 = now();
      const out = await raw.run(input, slots);
      session.stats.ms += now() - t0;
      session.stats.calls++;
      session.stats.positions += batch;
      session.stats.slots += slots;
      if (slots === batch) return out;
      const policy = out.policy.slice(0, batch * LC0_POLICY_SIZE);
      const wdl = out.wdl.slice(0, batch * 3);
      return out.movesLeft === undefined ? { policy, wdl } : { policy, wdl, movesLeft: out.movesLeft.slice(0, batch) };
    },
  };
}

async function sessions(sizes: readonly number[]): Promise<Map<number, Session>> {
  const out = new Map<number, Session>();
  for (const size of [...new Set(sizes)]) {
    const raw = await createRawNetwork();
    // The first inference of a DirectML session fixes the batch size it is fast for (docs/benchmarks/README.md)
    await raw.run(new Float32Array(size * LC0_INPUT_SIZE), size);
    const holder = { size, stats: freshStats() };
    const network = shapedNetwork(holder, raw);
    const session: Session = {
      size,
      raw,
      evaluator: new Lc0Evaluator(network),
      get stats() {
        return holder.stats;
      },
      set stats(s: NetworkStats) {
        holder.stats = s;
      },
    };
    out.set(size, session);
  }
  return out;
}

// ---- Instrumentation (wrappers only; the search and the selectors are unchanged) ----

/** Times and checks every evaluator call: nonempty, at most maxBatch, distinct, nonterminal */
function instrumented(inner: Evaluator, maxBatch: number) {
  const stats = { calls: 0, states: 0, ms: 0, perCallMs: [] as number[], keys: [] as string[][], problems: [] as string[] };
  const evaluator: Evaluator = {
    async evaluate(states) {
      if (states.length === 0 || states.length > maxBatch) stats.problems.push(`call of ${states.length} states, N = ${maxBatch}`);
      const keys = states.map(stateKey);
      if (new Set(keys).size !== keys.length) stats.problems.push('duplicate states in one evaluator call');
      for (const s of states) if (s.isTerminal()) stats.problems.push(`terminal state sent to the evaluator: ${s.fen()}`);
      stats.keys.push(keys);
      const t0 = now();
      const result = await inner.evaluate(states);
      const ms = now() - t0;
      stats.ms += ms;
      stats.perCallMs.push(ms);
      stats.calls++;
      stats.states += states.length;
      return result;
    },
    async dispose() {},
  };
  return { evaluator, stats };
}

/** Host-observed latency of every select() call: for the GPU selector this is upload + dispatch + readback, not kernel time */
function timedSelector(inner: ParticleSelector) {
  const perCallMs: number[] = [];
  const selector: ParticleSelector = {
    name: inner.name,
    async select(request) {
      const t0 = now();
      try {
        return await inner.select(request);
      } finally {
        perCallMs.push(now() - t0);
      }
    },
  };
  return { selector, perCallMs };
}

let device: GpuDeviceLike | null = null;
async function gpuDevice(): Promise<GpuDeviceLike> {
  if (device === null) device = (await acquire(await loadDawn())).device;
  return device;
}

type Kind = 'cpu' | 'gpu';

interface SearchResult {
  readonly selector: Kind;
  readonly particles: number;
  readonly iterations: number;
  readonly selectorSetupMs: number;
  readonly searchCreateMs: number;
  readonly setupMs: number;
  readonly loopMs: number;
  readonly totalMs: number;
  readonly selectorMs: number;
  readonly selectorPerIterationMs: readonly number[];
  readonly evaluatorMs: number;
  readonly evaluatorCalls: number;
  readonly evaluatorPerCallMs: readonly number[];
  readonly evaluatorBatchSizes: readonly number[];
  readonly networkMs: number;
  readonly networkSlots: number;
  readonly iterationMs: readonly number[];
  readonly trajectories: number;
  readonly uniqueEvaluated: number;
  readonly terminalTrajectories: number;
  readonly duplicateTrajectories: number;
  readonly survivingTrajectories: number;
  readonly createdNodes: number;
  readonly createdTerminalNodes: number;
  readonly nodeCount: number;
  readonly iterationsWithoutCall: number;
  readonly move: string;
  readonly rootValue: number;
  readonly rootTop5: readonly (readonly [string, number])[];
  readonly problems: readonly string[];
  readonly traces: readonly IterationTrace[];
  readonly view: readonly PmctsNodeView[];
  readonly output: PmctsRootOutput;
  readonly keys: readonly string[][];
}

async function runSearch(kind: Kind, root: ChessState, particles: number, inner: Evaluator, session: Session | null, options: { check?: boolean } = {}): Promise<SearchResult> {
  const iterations = TRAJECTORIES / particles;
  const probe = instrumented(inner, particles);
  if (session !== null) session.stats = freshStats();
  const problems: string[] = [];
  const t0 = now();
  let gpu: GpuParticleSelector | null = null;
  if (kind === 'gpu') gpu = await GpuParticleSelector.create(await gpuDevice(), particleCapacity({ particles, iterations }));
  const t1 = now();
  const timed = timedSelector(gpu ?? cpuSelector);
  const traces: IterationTrace[] = [];
  const iterationMs: number[] = [];
  let search: ParticleMcts;
  let t2: number;
  let t3: number;
  try {
    search = await ParticleMcts.create(root, probe.evaluator, { particles, iterations, seed: SEED, selector: timed.selector });
    t2 = now();
    for (let i = 0; i < iterations; i++) {
      const s = now();
      const trace = await search.runIteration();
      iterationMs.push(now() - s);
      traces.push(trace);
      if (options.check === true) {
        try {
          assertIterationTrace(trace, particles);
          assertParticleTree(search);
        } catch (error) {
          problems.push(`iteration ${i}: ${(error as Error).message}`);
        }
      }
    }
    t3 = now();
  } finally {
    gpu?.destroy();
  }

  // ---- Checks that cost nothing inside the timed region ----
  if (options.check === true) {
    try {
      await search.runIteration();
      problems.push('runIteration past the budget did not throw');
    } catch (error) {
      if (!(error instanceof PmctsError) || error.code !== 'budget-exhausted') problems.push(`past the budget: ${(error as Error).message}`);
    }
    if (gpu !== null) {
      try {
        await gpu.select({ tree: search.flat, dirty: [], iteration: 0, particles, maxDepth: search.maxDepth, key: 0 });
        problems.push('select after destroy() did not throw');
      } catch (error) {
        if (!(error instanceof GpuParticleError) || error.code !== 'disposed') problems.push(`select after destroy(): ${(error as Error).message}`);
      }
    }
  }
  const view = search.describe();
  const output = search.rootOutput();
  if (search.iterations !== iterations) problems.push(`iterations ${search.iterations}, expected ${iterations}`);
  const created = traces.reduce((s, t) => s + t.created.length, 0);
  if (view.length !== 1 + created) problems.push(`node count ${view.length} ≠ 1 + ${created} created`);
  if (view.length > particles * iterations + 1) problems.push('node count above N·M + 1');
  for (const t of traces) {
    if (t.particles.length !== particles) problems.push(`iteration ${t.iteration}: ${t.particles.length} particles`);
    if (t.survivors.length < 1 || t.survivors.length > particles) problems.push(`iteration ${t.iteration}: ${t.survivors.length} survivors`);
    const leafSlots = new Set(t.particles.filter((p) => p.end === 'leaf').map((p) => p.slots.at(-1)));
    if (t.created.length !== leafSlots.size) problems.push(`iteration ${t.iteration}: ${t.created.length} created for ${leafSlots.size} unique leaves`);
    if (t.evaluated > t.created.length) problems.push(`iteration ${t.iteration}: evaluated ${t.evaluated} > created ${t.created.length}`);
    for (const p of t.particles) if (!Number.isFinite(p.logWeight) || !Number.isFinite(p.selectionLogWeight)) problems.push(`iteration ${t.iteration}: nonfinite weight`);
    for (const b of t.backups) if (![b.nu, b.ess].every(Number.isFinite)) problems.push(`iteration ${t.iteration}: nonfinite backup at node ${b.node}`);
  }
  for (const n of view) {
    if (!Number.isFinite(n.v) || n.v < -1 || n.v > 1 || !Number.isFinite(n.M) || n.M < 1) problems.push(`node ${n.index}: v = ${n.v}, M = ${n.M}`);
    if (n.kind === 'terminal' && (n.v !== n.rawValue || ![-1, 0, 1].includes(n.rawValue))) problems.push(`terminal node ${n.index}: v = ${n.v}, exact ${n.rawValue}`);
  }
  // One root call, then one call per iteration with evaluated leaves, of exactly that many states
  const expected = traces.filter((t) => t.evaluated > 0).map((t) => t.evaluated);
  const actual = probe.stats.keys.slice(1).map((k) => k.length);
  if (probe.stats.keys[0]?.length !== 1) problems.push('the first evaluator call is not the root alone');
  if (!isDeepStrictEqual(expected, actual)) problems.push('evaluator calls do not match the iteration traces');
  // Root output: legal move, finite value, normalized policies
  if (!root.legalMoveIds().includes(output.move)) problems.push(`root move ${output.move} is not legal`);
  if (!Number.isFinite(output.value) || Math.abs(output.value) > 1) problems.push(`root value ${output.value}`);
  const sp = output.children.reduce((s, c) => s + c.searchPolicy, 0);
  const vp = output.children.reduce((s, c) => s + c.visitedPolicy, 0);
  if (Math.abs(sp - 1) > 1e-9 || Math.abs(vp - 1) > 1e-9) problems.push(`root policies sum to ${sp} and ${vp}`);
  for (const c of output.children) {
    if (![c.prior, c.searchPolicy, c.visitedPolicy, c.visits].every((x) => Number.isFinite(x) && x >= 0)) problems.push(`root child ${c.move}: nonfinite or negative statistic`);
    if ((c.q === null) !== (c.visits === 0) || (c.q !== null && (!Number.isFinite(c.q) || Math.abs(c.q) > 1))) problems.push(`root child ${c.move}: q = ${c.q}, visits ${c.visits}`);
  }
  const rootPriors = output.children.reduce((s, c) => s + c.prior, 0);
  if (Math.abs(rootPriors - 1) > 1e-5) problems.push(`root priors sum to ${rootPriors}`);
  if (session !== null && SHAPE === 'padded' && session.stats.slots !== session.stats.calls * session.size) problems.push('a network call was not padded');

  const survivors = traces.reduce((s, t) => s + t.survivors.length, 0);
  const createdTerminal = traces.reduce((s, t) => s + t.created.filter((c) => view[c]!.kind === 'terminal').length, 0);
  return {
    selector: kind,
    particles,
    iterations,
    selectorSetupMs: t1 - t0,
    searchCreateMs: t2 - t1,
    setupMs: t2 - t0,
    loopMs: t3 - t2,
    totalMs: t3 - t0,
    selectorMs: timed.perCallMs.reduce((s, x) => s + x, 0),
    selectorPerIterationMs: timed.perCallMs,
    evaluatorMs: probe.stats.ms,
    evaluatorCalls: probe.stats.calls,
    evaluatorPerCallMs: probe.stats.perCallMs,
    evaluatorBatchSizes: probe.stats.keys.map((k) => k.length),
    networkMs: session?.stats.ms ?? 0,
    networkSlots: session?.stats.slots ?? 0,
    iterationMs,
    trajectories: particles * iterations,
    uniqueEvaluated: probe.stats.states - 1,
    terminalTrajectories: traces.reduce((s, t) => s + t.particles.filter((p) => p.end === 'terminal').length, 0),
    duplicateTrajectories: particles * iterations - survivors,
    survivingTrajectories: survivors,
    createdNodes: created,
    createdTerminalNodes: createdTerminal,
    nodeCount: view.length,
    iterationsWithoutCall: traces.filter((t) => t.evaluated === 0).length,
    move: output.move,
    rootValue: output.value,
    rootTop5: output.children
      .filter((c) => c.visits > 0)
      .sort((a, b) => b.visits - a.visits)
      .slice(0, 5)
      .map((c) => [c.move, c.visits] as const),
    problems: [...problems, ...probe.stats.problems],
    traces,
    view,
    output,
    keys: probe.stats.keys,
  };
}

/** The raw per-repetition record: everything but the trees and traces */
function summary(r: SearchResult) {
  const { traces: _t, view: _v, output: _o, keys: _k, ...rest } = r;
  return rest;
}

function write(name: string, data: unknown): void {
  if (OUT === undefined) return;
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(`${OUT}/${name}.json`, JSON.stringify(data, null, 1));
}

/** Exact whole-search equality: trees, traces, root outputs and evaluator call sequences (Object.is on every number) */
function sameSearch(a: SearchResult, b: SearchResult): string[] {
  const out: string[] = [];
  if (!isDeepStrictEqual(a.view, b.view)) out.push('describe()');
  if (!isDeepStrictEqual(a.traces, b.traces)) out.push('traces');
  if (!isDeepStrictEqual(a.output, b.output)) out.push('rootOutput()');
  if (!isDeepStrictEqual(a.keys, b.keys)) out.push('evaluator calls');
  return out;
}

// ---- Modes ----

describe.runIf(MODE === 'validate')('Phase B live validation', () => {
  it('runs complete live ParticleMcts searches with both selectors, replay-equivalent', async () => {
    const pool = await sessions(PARTICLES);
    await gpuDevice();
    const results: Record<string, unknown>[] = [];
    const failures: string[] = [];
    for (const [rootName, root] of ROOTS) {
      for (const N of PARTICLES) {
        const key = `${rootName}|N${N}|M${TRAJECTORIES / N}`;
        const session = pool.get(N)!;

        // (a) + recording: the live CPU search records every evaluation it requests (all are first requests, so it is a live search)
        const table = new Map<string, Evaluation>();
        const cpuLive = await runSearch('cpu', root, N, recordThroughEvaluator(session.evaluator, table), session, { check: true });
        const gpuLive = await runSearch('gpu', root, N, session.evaluator, session, { check: true });

        // (b) replay of the recorded table through both selectors
        const replays: Partial<Record<Kind, SearchResult>> = {};
        const replayErrors: string[] = [];
        for (const kind of ['cpu', 'gpu'] as const) {
          try {
            replays[kind] = await runSearch(kind, root, N, replayEvaluator(table), null, { check: true });
          } catch (error) {
            replayErrors.push(`${kind} replay: ${(error as Error).message}`);
          }
        }
        const recordedVsCpu = replays.cpu === undefined ? ['not run'] : sameSearch(cpuLive, replays.cpu);
        const recordedVsGpu = replays.gpu === undefined ? ['not run'] : sameSearch(cpuLive, replays.gpu);

        // (c) live CPU vs live GPU, reported only
        const liveDiff = sameSearch(cpuLive, gpuLive);

        const problems = [
          ...cpuLive.problems.map((p) => `cpu live: ${p}`),
          ...gpuLive.problems.map((p) => `gpu live: ${p}`),
          ...(replays.cpu?.problems ?? []).map((p) => `cpu replay: ${p}`),
          ...(replays.gpu?.problems ?? []).map((p) => `gpu replay: ${p}`),
          ...replayErrors,
        ];
        if (recordedVsCpu.length > 0) problems.push(`CPU replay differs from the recording in ${recordedVsCpu.join(', ')}`);
        if (recordedVsGpu.length > 0) problems.push(`GPU replay differs from the recording in ${recordedVsGpu.join(', ')}`);
        if (problems.length > 0) failures.push(`${key}: ${problems.slice(0, 6).join('; ')}`);
        results.push({
          config: key,
          root: rootName,
          particles: N,
          iterations: TRAJECTORIES / N,
          replay: { recordedStates: table.size, cpuEqual: recordedVsCpu.length === 0, gpuEqual: recordedVsGpu.length === 0, cpuDiff: recordedVsCpu, gpuDiff: recordedVsGpu, errors: replayErrors },
          live: { cpu: summary(cpuLive), gpu: summary(gpuLive), sameMove: cpuLive.move === gpuLive.move, identicalSearch: liveDiff.length === 0, differsIn: liveDiff },
          problems,
        });
      }
    }
    write('validate', { run: RUN, trajectories: TRAJECTORIES, particles: PARTICLES, seed: SEED, shape: SHAPE, results, failures });
    device?.destroy();
    expect(failures).toEqual([]);
  });
});

describe.runIf(MODE === 'time')('Phase B live timing', () => {
  it('times CPU-selected and GPU-selected ParticleMcts end to end, paired', async () => {
    const pool = await sessions(PARTICLES);
    await gpuDevice();
    const records: Record<string, unknown>[] = [];
    for (const [rootName, root] of ROOTS) {
      for (const N of PARTICLES) {
        const session = pool.get(N)!;
        for (let rep = -WARMUP; rep < REPS; rep++) {
          // Alternated order per repetition and run, so neither selector is always first
          const order: Kind[] = (rep + WARMUP + RUN) % 2 === 0 ? ['cpu', 'gpu'] : ['gpu', 'cpu'];
          for (const [position, kind] of order.entries()) {
            gc();
            const r = await runSearch(kind, root, N, session.evaluator, session);
            if (r.problems.length > 0) throw new Error(`${rootName} N${N} ${kind}: ${r.problems.join('; ')}`);
            if (rep >= 0) records.push({ root: rootName, rep, run: RUN, orderPosition: position, ...summary(r) });
          }
        }
      }
    }
    write(`time-run${RUN}`, { run: RUN, trajectories: TRAJECTORIES, particles: PARTICLES, seed: SEED, shape: SHAPE, warmup: WARMUP, reps: REPS, records });
    device?.destroy();
    expect(records.length).toBe(ROOTS.length * PARTICLES.length * REPS * 2);
  });
});

describe.runIf(MODE === 'dml-probe')('DirectML batch-shape probe', () => {
  it('times a session warmed at N at N and at smaller batch sizes', async () => {
    const rows: Record<string, unknown>[] = [];
    for (const N of PARTICLES) {
      const raw = await createRawNetwork();
      await raw.run(new Float32Array(N * LC0_INPUT_SIZE), N);
      const sizes = [...new Set([N, Math.max(1, N >> 1), Math.max(1, N >> 2), 1])];
      for (const size of sizes) {
        const ms: number[] = [];
        for (let k = 0; k < 6; k++) {
          const t0 = now();
          await raw.run(new Float32Array(size * LC0_INPUT_SIZE), size);
          ms.push(now() - t0);
        }
        rows.push({ warmedAt: N, size, ms: ms.slice(1) });
      }
      await raw.dispose?.();
    }
    write('dml-probe', { rows });
    expect(rows.length).toBeGreaterThan(0);
  });
});
