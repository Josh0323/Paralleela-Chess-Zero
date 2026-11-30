/**
 * Milestone 3 Step 0: phase timing of the shipped batched PUCT search (BatchedMcts, origin/feat/batched-puct @ b433cb1)
 *
 * Run through `npm run bench:mcts` (scripts/bench-mcts.mjs), which starts one process per tier and run. Not part of `npm test`,
 * `npm run test:gpu` or `npm run bench:gpu-select`: none of their configs matches *.mcts-bench.ts or test/mcts-bench/
 *
 * Nothing under src/ is edited. The search is driven exactly as createBatchedPuctSearch drives it (create, then
 * runBatch(nodes − simulations) until the budget is spent); the 'adapter' method runs createBatchedPuctSearch itself, and its
 * evaluator calls must equal the driver's
 *
 * PCZ_MCTS_TIER selects what this process does (plan §2, §5):
 * - 'record' Builds the replay table: one search per configuration through a record-through cache over the source evaluator,
 *            written with each configuration's call-sequence and tree fingerprints to PCZ_BENCH_OUT/recording.json
 * - '1'      Tier 1, no module is mocked. Methods, in a seeded rotated order per repetition:
 *              plain    create + runBatch loop, timed as a whole only
 *              tier1    the same loop with a timestamp before and after each runBatch and a timedEvaluator, giving per batch
 *                       gather (runBatch start → evaluate entered), evaluate (P4), post (evaluate settled → runBatch returned)
 *              adapter  createBatchedPuctSearch end to end, for the adapter overhead P8
 * - '2'      Tier 2: selectPuctAction, applyVirtualLoss, backupPath, readEvaluations, expandedNode, terminalNode (vi.doMock with
 *            importOriginal) and ChessState.prototype.play/status/legalMoveIds are wrapped by test/helpers/mcts-profile.ts.
 *            Methods: passthrough (wrappers present, profiler off, Tier 1 timestamps on) and tier2 (profiler on). Every tier2 batch's
 *            probe call counts are checked against exact relations to its BatchTrace, so a mock that did not take effect fails
 *
 * Evaluator modes: 'replay' serves the shared recording (PCZ_MCTS_RECORDING, pinned by PCZ_MCTS_RECORDING_SHA256), so every
 * process times identical work; with PCZ_MCTS_EVALUATOR=lc0, 'live' also times the real evaluator. The two are reported separately
 *
 * Correctness (plan §5, acceptance 1), before any timing of a configuration:
 * - replay: instrumented and uninstrumented runs must give identical describe(), evaluator call lists and BatchTraces, the adapter's
 *   call list must equal the driver's, and the reference run must match the recording's fingerprints (all asserted)
 * - live lc0: the same comparisons are recorded, not asserted, since GPU inference need not be deterministic (plan §4)
 *
 * Other environment: PCZ_MCTS_MODEL, PCZ_MCTS_ORT_OPTIONS (JSON session options), PCZ_MCTS_RUN, PCZ_BENCH_OUT, PCZ_BENCH_SMOKE=1,
 * and the grid filters PCZ_MCTS_ROOTS, PCZ_MCTS_BATCHES, PCZ_MCTS_NODES, PCZ_MCTS_PUCT, PCZ_MCTS_WARMUP, PCZ_MCTS_REPS
 *
 * Only the dependency-free profiler is imported statically. Everything that reaches src/ is imported after the Tier 2 mocks are
 * registered, because test/helpers/mcts.ts imports src/index.js and would otherwise load batched.ts with the real functions bound
 */

import { afterAll, describe, expect, it, vi } from 'vitest';

import type { BatchTrace, ChessState, Evaluation, Evaluator, MoveId, PuctOptions, SearchParams, TreeView, Wdl } from '../../src/index.js';
import type { Lc0Network, OrtSessionLike, OrtTensorConstructor } from '../../src/index.js';
import type { BatchedMcts } from '../../src/mcts/batched.js';
import { calibrateProbe, fingerprint, profiler, sha256Hex, summarize, type ProbeCalibration, type ProbeStat, type Summary } from '../helpers/mcts-profile.js';
import type { EvaluatorCallTiming } from '../helpers/timing-evaluator.js';

// ---- Environment ----

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const TIER = env['PCZ_MCTS_TIER'] ?? '1';
if (TIER !== '1' && TIER !== '2' && TIER !== 'record') throw new Error(`PCZ_MCTS_TIER must be record, 1 or 2, received ${TIER}`);
const EVALUATOR = env['PCZ_MCTS_EVALUATOR'] ?? 'synthetic';
if (EVALUATOR !== 'synthetic' && EVALUATOR !== 'lc0') throw new Error(`PCZ_MCTS_EVALUATOR must be synthetic or lc0, received ${EVALUATOR}`);
const SMOKE = env['PCZ_BENCH_SMOKE'] === '1';
const OUT_DIR = env['PCZ_BENCH_OUT'];
const RUN = Number(env['PCZ_MCTS_RUN'] ?? '0');
const RECORDING_PATH = env['PCZ_MCTS_RECORDING'];
const RECORDING_SHA256 = env['PCZ_MCTS_RECORDING_SHA256'];
const list = (name: string): string[] | null => {
  const raw = env[name];
  return raw === undefined || raw.trim() === '' ? null : raw.split(',').map((s) => s.trim()).filter(Boolean);
};
const intEnv = (name: string, fallback: number): number => {
  const raw = env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isSafeInteger(n) || n < 0) throw new Error(`${name} must be a nonnegative integer, received ${raw}`);
  return n;
};

/** Plan §4: B ∈ {1, 4, 16, 64}, nodes ∈ {100, 800}, PMCTS v4 Table 1 with unvisited value 0 (UI default) and C1 */
const BATCHES = (list('PCZ_MCTS_BATCHES') ?? (SMOKE ? ['1', '16'] : ['1', '4', '16', '64'])).map(Number);
const NODES = (list('PCZ_MCTS_NODES') ?? (SMOKE ? ['100'] : ['100', '800'])).map(Number);
const PUCT_NAMES = list('PCZ_MCTS_PUCT') ?? ['pmcts-v4', 'c1'];
const ROOT_NAMES = list('PCZ_MCTS_ROOTS') ?? (SMOKE ? ['start', 'seeded-midgame'] : null);
const SCHEDULE = { warmup: intEnv('PCZ_MCTS_WARMUP', SMOKE ? 1 : 3), reps: intEnv('PCZ_MCTS_REPS', SMOKE ? 2 : 10) };
const ORDER_SEED = 3031;
const MIDGAME_SEED = 565;
const MIDGAME_PLIES = 20;

// ---- Tier 2 wrappers, registered before anything imports src/ ----

if (TIER === '2') {
  vi.doMock('../../src/search/select.js', async (importOriginal) => {
    const m = await importOriginal<typeof import('../../src/search/select.js')>();
    return { ...m, selectPuctAction: profiler.wrap('selectPuctAction', m.selectPuctAction) };
  });
  vi.doMock('../../src/search/edge.js', async (importOriginal) => {
    const m = await importOriginal<typeof import('../../src/search/edge.js')>();
    return { ...m, applyVirtualLoss: profiler.wrap('applyVirtualLoss', m.applyVirtualLoss) };
  });
  vi.doMock('../../src/search/value.js', async (importOriginal) => {
    const m = await importOriginal<typeof import('../../src/search/value.js')>();
    return { ...m, backupPath: profiler.wrap('backupPath', m.backupPath) };
  });
  vi.doMock('../../src/mcts/evaluation.js', async (importOriginal) => {
    const m = await importOriginal<typeof import('../../src/mcts/evaluation.js')>();
    return { ...m, readEvaluations: profiler.wrapAsync('readEvaluations', m.readEvaluations) };
  });
  vi.doMock('../../src/mcts/node.js', async (importOriginal) => {
    const m = await importOriginal<typeof import('../../src/mcts/node.js')>();
    return { ...m, expandedNode: profiler.wrap('expandedNode', m.expandedNode), terminalNode: profiler.wrap('terminalNode', m.terminalNode) };
  });
}

const lib = await import('../../src/index.js');
const { BatchedMcts: Batched, batchedTreeAccess } = await import('../../src/mcts/batched.js');
const { checkTree } = await import('../../src/mcts/invariants.js');
const { C1, F2_FEN, F4_FEN, FOOLS_MATE } = await import('../fixtures/mcts.js');
const { playAll } = await import('../helpers/assertions.js');
const { measurementOrders } = await import('../helpers/bench-order.js');
const timing = await import('../helpers/timing-evaluator.js');

if (TIER === '2') {
  // Wrapped on the prototype, so every ChessState in this process goes through the profiler; it does nothing while disabled
  const proto = lib.ChessState.prototype;
  proto.play = profiler.wrap('play', proto.play);
  proto.status = profiler.wrap('status', proto.status);
  proto.legalMoveIds = profiler.wrap('legalMoveIds', proto.legalMoveIds);
}

const now = (): number => performance.now();
const gc = (): void => (globalThis as { gc?: () => void }).gc?.();

// ---- Workload (plan §4) ----

function seededMidgame(): { state: ChessState; seed: number; moves: readonly string[] } {
  for (let seed = MIDGAME_SEED; ; seed++) {
    const rng = lib.createRng(seed);
    let state = lib.ChessState.initial();
    for (let ply = 0; ply < MIDGAME_PLIES && !state.isTerminal(); ply++) {
      const legal = state.legalMoveIds();
      state = state.play(legal[Math.floor(rng() * legal.length)]!);
    }
    if (!state.isTerminal()) return { state, seed, moves: state.history() };
  }
}

const midgame = seededMidgame();
const ALL_ROOTS: ReadonlyMap<string, ChessState> = new Map([
  // The roots of test/mcts/batched.test.ts, plus a seeded midgame
  ['start', lib.ChessState.initial()],
  ['mate-in-one-black', playAll(lib.ChessState.initial(), FOOLS_MATE.slice(0, 3))],
  ['mate-in-one-white', lib.ChessState.fromFen(F4_FEN)],
  ['fifty-move-one-ply', lib.ChessState.fromFen(F2_FEN)],
  ['middlegame', playAll(lib.ChessState.initial(), ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6', 'b5a4', 'g8f6'])],
  ['seeded-midgame', midgame.state],
]);
const PUCTS: ReadonlyMap<string, PuctOptions> = new Map<string, PuctOptions>([
  ['pmcts-v4', { exploration: lib.PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 }],
  ['c1', C1.puct],
]);
for (const name of ROOT_NAMES ?? []) if (!ALL_ROOTS.has(name)) throw new Error(`Unknown root ${name}; known: ${[...ALL_ROOTS.keys()].join(', ')}`);
for (const name of PUCT_NAMES) if (!PUCTS.has(name)) throw new Error(`Unknown puct ${name}; known: ${[...PUCTS.keys()].join(', ')}`);

interface Config {
  readonly key: string;
  readonly root: string;
  readonly state: ChessState;
  readonly batchSize: number;
  readonly nodes: number;
  readonly puctName: string;
  readonly puct: PuctOptions;
}

const CONFIGS: Config[] = [];
for (const root of ROOT_NAMES ?? [...ALL_ROOTS.keys()]) {
  for (const puctName of PUCT_NAMES) {
    for (const nodes of NODES) {
      for (const batchSize of BATCHES) {
        CONFIGS.push({ key: `${root}|B${batchSize}|N${nodes}|${puctName}`, root, state: ALL_ROOTS.get(root)!, batchSize, nodes, puctName, puct: PUCTS.get(puctName)! });
      }
    }
  }
}

// ---- Evaluators ----

interface NodeFs {
  existsSync(path: string): boolean;
  mkdirSync(path: string, options: { recursive: boolean }): void;
  readFileSync(path: string, encoding: 'utf8'): string;
  writeFileSync(path: string, data: string): void;
}
const NODE_FS = 'node:fs';
const fs = (await import(NODE_FS)) as NodeFs;

interface OrtNode {
  readonly InferenceSession: { create(path: string, options?: unknown): Promise<OrtSessionLike> };
  readonly Tensor: OrtTensorConstructor;
}

async function liveSource(): Promise<{ evaluator: Evaluator; info: Record<string, unknown> }> {
  if (EVALUATOR === 'synthetic') return { evaluator: timing.syntheticEvaluator(), info: { kind: 'synthetic' } };
  const model = env['PCZ_MCTS_MODEL'];
  if (model === undefined || !fs.existsSync(model)) throw new Error('PCZ_MCTS_EVALUATOR=lc0 needs PCZ_MCTS_MODEL, a verified model path (scripts/bench-mcts.mjs sets it)');
  const options = JSON.parse(env['PCZ_MCTS_ORT_OPTIONS'] ?? '{}') as unknown;
  const ORT_NODE = 'onnxruntime-node';
  const ort = (await import(ORT_NODE)) as OrtNode;
  const network: Lc0Network = lib.createOrtNetwork(await ort.InferenceSession.create(model, options), ort.Tensor);
  return { evaluator: new lib.Lc0Evaluator(network), info: { kind: 'lc0', sessionOptions: options } };
}

const source = await liveSource();

/** 'replay' is always measured; with lc0, 'live' is measured too (plan §4: replay isolates search overhead, live is F_real) */
type EvalMode = 'replay' | 'live';
const EVAL_MODES: readonly EvalMode[] = TIER === 'record' ? [] : EVALUATOR === 'lc0' ? ['live', 'replay'] : ['replay'];

// ---- Driver ----

type Instrument = 'none' | 'tier1' | 'tier2';

interface BatchSample {
  readonly t0: number;
  readonly t1: number;
  readonly calls: readonly EvaluatorCallTiming[];
  readonly trace: BatchTrace;
  readonly stats: Map<string, ProbeStat> | null;
}

interface SearchRun {
  readonly search: BatchedMcts;
  readonly createMs: number;
  readonly loopMs: number;
  readonly traces: readonly BatchTrace[];
  readonly batches: readonly BatchSample[];
  readonly calls: readonly (readonly string[])[] | null;
}

/** Runs one search to its budget, exactly as createBatchedPuctSearch's loop calls BatchedMcts */
async function runSearch(cfg: Config, inner: Evaluator, instrument: Instrument, record: boolean): Promise<SearchRun> {
  const recorder = record ? timing.callRecorder(inner) : null;
  const base = recorder ?? inner;
  const timed =
    instrument === 'none'
      ? null
      : timing.timedEvaluator(base, {
          onEnter: () => {
            profiler.segment = 'evaluate';
            if (profiler.enabled) profiler.enter('evaluate');
          },
          onExit: () => {
            if (profiler.enabled) profiler.exit();
            profiler.segment = 'post';
          },
        });
  const evaluator = timed ?? base;
  profiler.enabled = false;
  profiler.segment = 'idle';
  const c0 = now();
  const search = await Batched.create(cfg.state, evaluator, { puct: cfg.puct, batchSize: cfg.batchSize });
  const c1 = now();
  const traces: BatchTrace[] = [];
  const batches: BatchSample[] = [];
  profiler.take();
  profiler.enabled = instrument === 'tier2';
  const l0 = now();
  try {
    if (timed === null) {
      while (search.simulations < cfg.nodes) traces.push(await search.runBatch(cfg.nodes - search.simulations));
    } else {
      while (search.simulations < cfg.nodes) {
        const before = timed.timings.length;
        profiler.segment = 'gather';
        const t0 = now();
        const trace = await search.runBatch(cfg.nodes - search.simulations);
        const t1 = now();
        profiler.segment = 'idle';
        traces.push(trace);
        batches.push({ t0, t1, calls: timed.timings.slice(before), trace, stats: instrument === 'tier2' ? profiler.take() : null });
      }
    }
  } finally {
    profiler.enabled = false;
    profiler.segment = 'idle';
  }
  const l1 = now();
  return { search, createMs: c1 - c0, loopMs: l1 - l0, traces, batches, calls: recorder?.calls ?? null };
}

function searchParams(cfg: Config): SearchParams {
  return { algorithm: 'puct', backend: 'cpu', nodes: cfg.nodes, exploration: cfg.puct.exploration, unvisitedValue: cfg.puct.unvisitedValue, moveTemperature: 0, seed: 0 };
}

async function runAdapter(cfg: Config, inner: Evaluator, record: boolean) {
  const recorder = record ? timing.callRecorder(inner) : null;
  const t0 = now();
  const result = await lib.createBatchedPuctSearch(cfg.batchSize)(cfg.state.snapshot(), searchParams(cfg), recorder ?? inner);
  return { result, totalMs: now() - t0, calls: recorder?.calls ?? null };
}

// ---- Shared replay recording (M3) ----

interface RecordedConfig {
  readonly calls: string;
  readonly describe: string;
  readonly traces: string;
  readonly evaluatorCalls: number;
  readonly evaluatedStates: number;
}
interface RecordingFile {
  readonly schema: 'pcz-mcts-recording/1';
  readonly evaluator: Record<string, unknown>;
  /** [stateKey (start FEN | history), priors in the evaluator's own Map order, wdl], sorted by stateKey */
  readonly entries: readonly (readonly [string, readonly (readonly [string, number])[], Wdl])[];
  readonly configs: Readonly<Record<string, RecordedConfig>>;
}

const table = new Map<string, Evaluation>();
const recordedConfigs: Record<string, RecordedConfig> = {};
let recordingInfo: { source: 'file' | 'in-process'; sha256: string | null; entries: number } = { source: 'in-process', sha256: null, entries: 0 };

if (TIER !== 'record' && RECORDING_PATH !== undefined) {
  const text = fs.readFileSync(RECORDING_PATH, 'utf8');
  const sha256 = await sha256Hex(text);
  if (RECORDING_SHA256 !== undefined && sha256 !== RECORDING_SHA256) throw new Error(`recording ${RECORDING_PATH} has sha256 ${sha256}, expected ${RECORDING_SHA256}`);
  const file = JSON.parse(text) as RecordingFile;
  if (file.schema !== 'pcz-mcts-recording/1') throw new Error(`recording schema ${String(file.schema)} is not pcz-mcts-recording/1`);
  if (JSON.stringify(file.evaluator) !== JSON.stringify(source.info)) {
    throw new Error(`recording evaluator ${JSON.stringify(file.evaluator)} differs from this process's ${JSON.stringify(source.info)}`);
  }
  for (const [key, priors, wdl] of file.entries) table.set(key, { priors: new Map(priors.map(([m, p]) => [m as MoveId, p])), wdl });
  Object.assign(recordedConfigs, file.configs);
  recordingInfo = { source: 'file', sha256, entries: table.size };
}

/** Runs one configuration through the record-through cache and stores its call-sequence and tree fingerprints */
async function recordConfig(cfg: Config): Promise<void> {
  const run = await runSearch(cfg, timing.recordThroughEvaluator(source.evaluator, table), 'none', true);
  const calls = run.calls!;
  recordedConfigs[cfg.key] = {
    calls: await fingerprint(calls),
    describe: await fingerprint(run.search.describe()),
    traces: await fingerprint(run.traces),
    evaluatorCalls: calls.length,
    evaluatedStates: calls.reduce((a, c) => a + c.length, 0),
  };
}

async function recordingFor(cfg: Config): Promise<RecordedConfig> {
  if (recordedConfigs[cfg.key] === undefined) {
    if (recordingInfo.source === 'file') throw new Error(`recording ${RECORDING_PATH} has no entry for ${cfg.key}; record it with the same grid`);
    await recordConfig(cfg);
    recordingInfo = { ...recordingInfo, entries: table.size };
  }
  return recordedConfigs[cfg.key]!;
}

// ---- Per-batch and per-run metrics ----

interface BatchMetrics {
  readonly runBatch: number;
  readonly gather: number;
  readonly evaluate: number;
  readonly post: number;
}

/** Structural, probe and correction failures; each test asserts that it added none */
const failures: string[] = [];

function batchMetrics(cfg: Config, b: BatchSample): BatchMetrics {
  const call = b.calls[0];
  // Acceptance 2: the three segments partition runBatch only if there is at most one evaluator call and it matches the trace
  if (b.calls.length > 1) failures.push(`${cfg.key}: ${b.calls.length} evaluator calls in one batch`);
  if ((call !== undefined) !== (b.trace.evaluated > 0)) failures.push(`${cfg.key}: evaluator call presence disagrees with trace.evaluated ${b.trace.evaluated}`);
  if (call !== undefined && call.size !== b.trace.evaluated) failures.push(`${cfg.key}: batch of ${call.size} but trace.evaluated ${b.trace.evaluated}`);
  const runBatch = b.t1 - b.t0;
  if (call === undefined) return { runBatch, gather: runBatch, evaluate: 0, post: 0 };
  return { runBatch, gather: call.enter - b.t0, evaluate: call.exit - call.enter, post: b.t1 - call.exit };
}

const K = {
  select: 'gather:batch>selectPuctAction',
  virtualLoss: 'gather:batch>applyVirtualLoss',
  play: 'gather:batch>play',
  status: 'gather:batch>status',
  terminalNode: 'gather:batch>terminalNode',
  terminalBackup: 'gather:batch>backupPath',
  readEvaluations: 'gather:batch>readEvaluations',
  evaluate: 'evaluate:readEvaluations>evaluate',
  validationLegal: 'post:readEvaluations>legalMoveIds',
  expandedNode: 'post:batch>expandedNode',
  constructionLegal: 'post:expandedNode>legalMoveIds',
  backup: 'post:batch>backupPath',
} as const;
const KNOWN_KEYS = new Set<string>(Object.values(K));

/**
 * B1: probe call counts that BatchedMcts.runBatch (batched.ts:143-241) implies for one batch, so a wrapper that is not in the
 * production call path, or fires where it should not, fails instead of reading as zero time
 * - walks = simulations + (collided ? 1 : 0); every walk selects at least once
 * - every walk after the first kept walk scores the root edge that walk holds a virtual loss on; B = 1 legitimately has none
 * - one readEvaluations and one evaluate call iff evaluated > 0; per evaluated leaf one validation legalMoveIds, one expandedNode
 *   (with one legalMoveIds) and one backupPath in post; one backupPath in gather per terminal simulation
 * - play and status once per kept walk and once per newly found terminal (terminalNode); revisited terminals call neither
 */
function probeFailures(cfg: Config, b: BatchSample): string[] {
  const s = b.stats!;
  const t = b.trace;
  const n = (key: string): number => s.get(key)?.calls ?? 0;
  const walks = t.simulations + (t.collided ? 1 : 0);
  const ev = t.evaluated;
  const terminalSims = t.simulations - ev;
  const newTerminals = n(K.terminalNode);
  const checks: [string, boolean][] = [
    [`selectPuctAction ${n(K.select)} ≥ walks ${walks}`, n(K.select) >= walks && walks >= 1],
    [`applyVirtualLoss ${n(K.virtualLoss)} ≥ ${Math.max(0, ev - 1) + (t.collided ? 1 : 0)}`, n(K.virtualLoss) >= Math.max(0, ev - 1) + (t.collided ? 1 : 0)],
    [`readEvaluations ${n(K.readEvaluations)} = ${ev > 0 ? 1 : 0}`, n(K.readEvaluations) === (ev > 0 ? 1 : 0)],
    [`evaluate ${n(K.evaluate)} = ${ev > 0 ? 1 : 0}`, n(K.evaluate) === (ev > 0 ? 1 : 0)],
    [`validation legalMoveIds ${n(K.validationLegal)} = ${ev}`, n(K.validationLegal) === ev],
    [`expandedNode ${n(K.expandedNode)} = ${ev}`, n(K.expandedNode) === ev],
    [`construction legalMoveIds ${n(K.constructionLegal)} = ${ev}`, n(K.constructionLegal) === ev],
    [`post backupPath ${n(K.backup)} = ${ev}`, n(K.backup) === ev],
    [`gather backupPath ${n(K.terminalBackup)} = ${terminalSims}`, n(K.terminalBackup) === terminalSims],
    [`terminalNode ${newTerminals} ≤ ${terminalSims}`, newTerminals <= terminalSims],
    [`play ${n(K.play)} = ${ev + newTerminals}`, n(K.play) === ev + newTerminals],
    [`status ${n(K.status)} = ${ev + newTerminals}`, n(K.status) === ev + newTerminals],
  ];
  const out = checks.filter(([, ok]) => !ok).map(([what]) => `${cfg.key}: probe count ${what}`);
  for (const key of s.keys()) if (!KNOWN_KEYS.has(key)) out.push(`${cfg.key}: unexpected probe ${key}`);
  return out;
}

const incl = (stats: ReadonlyMap<string, ProbeStat>, key: string): number => stats.get(key)?.inclusive ?? 0;

let calibration: ProbeCalibration | null = null;

/**
 * Plan §5 correction: inclusive − calls × in-window cost − nested probe calls × outer cost
 * Never clamped; a negative result means the calibration exceeds the measurement and is reported by the caller
 */
function corrected(stat: ProbeStat | undefined): number {
  if (stat === undefined) return 0;
  if (calibration === null) return Number.NaN;
  return stat.inclusive - stat.calls * calibration.inWindowMs.median - stat.nested * calibration.outerMs.median;
}

/** Plan §1 phases from probe statistics, with a function that turns one probe's statistics into ms */
function phases(stats: ReadonlyMap<string, ProbeStat>, ms: (stat: ProbeStat | undefined) => number) {
  const v = (key: string) => ms(stats.get(key));
  const evaluate = v(K.evaluate);
  return {
    P1_select: v(K.select),
    P2_virtualLoss: v(K.virtualLoss),
    P3_leafPrep: v(K.play) + v(K.status),
    P3t_terminalCommit: v(K.terminalNode) + v(K.terminalBackup),
    P4_evaluate: evaluate,
    // readEvaluations minus the evaluator call nested in it: checkEvaluation, including its legalMoveIds
    P5_validation: v(K.readEvaluations) - evaluate,
    P6_construction: v(K.expandedNode),
    P7_backup: v(K.backup),
  };
}
type Phases = ReturnType<typeof phases>;
const PHASE_NAMES = ['P1_select', 'P2_virtualLoss', 'P3_leafPrep', 'P3t_terminalCommit', 'P4_evaluate', 'P5_validation', 'P6_construction', 'P7_backup'] as const;
const rawMs = (stat: ProbeStat | undefined): number => stat?.inclusive ?? 0;

function runRecord(cfg: Config, run: SearchRun) {
  const metrics = run.batches.map((b) => batchMetrics(cfg, b));
  const sum = (f: (m: BatchMetrics) => number) => metrics.reduce((a, m) => a + f(m), 0);
  const out: Record<string, unknown> = {
    createMs: run.createMs,
    loopMs: run.loopMs,
    batches: run.traces.length,
    evaluatedLeaves: run.traces.reduce((a, t) => a + t.evaluated, 0),
    terminalSimulations: run.traces.reduce((a, t) => a + t.simulations - t.evaluated, 0),
    collidedBatches: run.traces.filter((t) => t.collided).length,
  };
  if (metrics.length === 0) return out;
  const sumRunBatch = sum((m) => m.runBatch);
  Object.assign(out, {
    sumRunBatchMs: sumRunBatch,
    gatherMs: sum((m) => m.gather),
    evaluateMs: sum((m) => m.evaluate),
    postMs: sum((m) => m.post),
    // Acceptance 2: Σ runBatch against the loop's wall time
    loopCoverage: sumRunBatch / run.loopMs,
    perBatchMedianMs: {
      runBatch: summarize(metrics.map((m) => m.runBatch)).median,
      gather: summarize(metrics.map((m) => m.gather)).median,
      evaluate: summarize(metrics.map((m) => m.evaluate)).median,
      post: summarize(metrics.map((m) => m.post)).median,
    },
  });
  if (run.batches[0]?.stats == null) return out;

  // Tier 2
  if (calibration === null) failures.push(`${cfg.key}: tier 2 run without a probe calibration`);
  const totals = new Map<string, ProbeStat>();
  const tgRawMs: number[] = [];
  const tgProbeCalls: number[] = [];
  const tgNestedProbeCalls: number[] = [];
  for (const b of run.batches) {
    failures.push(...probeFailures(cfg, b));
    const sel = b.stats!.get(K.select);
    const vl = b.stats!.get(K.virtualLoss);
    tgRawMs.push((sel?.inclusive ?? 0) + (vl?.inclusive ?? 0));
    tgProbeCalls.push((sel?.calls ?? 0) + (vl?.calls ?? 0));
    tgNestedProbeCalls.push((sel?.nested ?? 0) + (vl?.nested ?? 0));
    for (const [key, s] of b.stats!) {
      const t = totals.get(key) ?? { calls: 0, inclusive: 0, nested: 0 };
      t.calls += s.calls;
      t.inclusive += s.inclusive;
      t.nested += s.nested;
      totals.set(key, t);
    }
  }
  // M1: T_g per batch with the same correction as the totals, from the raw values kept alongside it
  const inWindow = calibration?.inWindowMs.median ?? Number.NaN;
  const outer = calibration?.outerMs.median ?? Number.NaN;
  const tgCorrectedMs = tgRawMs.map((raw, i) => raw - tgProbeCalls[i]! * inWindow - tgNestedProbeCalls[i]! * outer);
  const raw = phases(totals, rawMs);
  const fixed: Phases = phases(totals, corrected);
  const negativeCorrectedPhases = PHASE_NAMES.filter((p) => fixed[p] < 0);
  const tgNegativeCorrectedBatches = tgCorrectedMs.filter((x) => x < 0).length;
  const gatherMs = out['gatherMs'] as number;
  const postMs = out['postMs'] as number;
  Object.assign(out, {
    probeTotals: Object.fromEntries(totals),
    phasesMs: { raw, corrected: fixed },
    negativeCorrectedPhases,
    // Gather time not covered by a probe: #walk's edges.map and Map lookups, the virtual.set loop, and probe overhead
    unattributedGatherMs: gatherMs - (raw.P1_select + raw.P2_virtualLoss + raw.P3_leafPrep + raw.P3t_terminalCommit),
    // Post time not covered: #commit's staged map and assignments, leaves.map, and promise hops back into runBatch
    unattributedPostMs: postMs - (raw.P5_validation + raw.P6_construction + raw.P7_backup),
    perBatchTg: { rawMs: tgRawMs, probeCalls: tgProbeCalls, nestedProbeCalls: tgNestedProbeCalls, correctedMs: tgCorrectedMs },
    perBatchMedianTgMs: summarize(tgCorrectedMs).median,
    perBatchMedianTgRawMs: summarize(tgRawMs).median,
    tgNegativeCorrectedBatches,
    fractions: {
      // Plan §1: F = (P1 + P2 [+ P3t + P7]) / runBatch wall time, here within the same instrumented run (see the runner for F over Tier 1)
      F_core: (fixed.P1_select + fixed.P2_virtualLoss) / sumRunBatch,
      F_extended: (fixed.P1_select + fixed.P2_virtualLoss + fixed.P3t_terminalCommit + fixed.P7_backup) / sumRunBatch,
      chessLayerOverSelection: (fixed.P3_leafPrep + fixed.P5_validation + fixed.P6_construction) / (fixed.P1_select + fixed.P2_virtualLoss),
    },
  });
  return out;
}

// ---- Correctness (plan §5, acceptance 1) ----

interface Outcome {
  readonly describe: TreeView;
  readonly calls: readonly (readonly string[])[];
  readonly traces: readonly BatchTrace[];
  readonly simulations: number;
}
const outcome = (run: SearchRun): Outcome => ({ describe: run.search.describe(), calls: run.calls!, traces: run.traces, simulations: run.search.simulations });

const sameOutcome = (a: Outcome, b: Outcome): boolean =>
  JSON.stringify(a.describe) === JSON.stringify(b.describe) && JSON.stringify(a.calls) === JSON.stringify(b.calls) && JSON.stringify(a.traces) === JSON.stringify(b.traces);

async function checkCorrectness(cfg: Config, mode: EvalMode, makeEvaluator: () => Evaluator, recorded: RecordedConfig) {
  const reference = await runSearch(cfg, makeEvaluator(), 'none', true);
  const ref = outcome(reference);
  const tree = batchedTreeAccess(reference.search);
  checkTree(tree.root, tree.simulations);
  const variants: Record<string, Outcome> = { tier1: outcome(await runSearch(cfg, makeEvaluator(), 'tier1', true)) };
  if (TIER === '2') variants['tier2'] = outcome(await runSearch(cfg, makeEvaluator(), 'tier2', true));
  const adapter = await runAdapter(cfg, makeEvaluator(), true);
  const adapterMatches = {
    calls: JSON.stringify(adapter.calls) === JSON.stringify(ref.calls),
    nodes: adapter.result.nodes === cfg.nodes,
    move: adapter.result.move === reference.search.greedyAction(),
  };
  const matches = Object.fromEntries(Object.entries(variants).map(([name, o]) => [name, sameOutcome(ref, o)]));
  const fingerprints = { describe: await fingerprint(ref.describe), calls: await fingerprint(ref.calls), traces: await fingerprint(ref.traces) };
  // M3: the replay reproduces the recording run's evaluator calls and tree
  const matchesRecording = { calls: fingerprints.calls === recorded.calls, describe: fingerprints.describe === recorded.describe, traces: fingerprints.traces === recorded.traces };
  if (mode === 'replay') {
    expect(matchesRecording).toEqual({ calls: true, describe: true, traces: true });
    for (const o of Object.values(variants)) {
      expect(o.describe).toEqual(ref.describe);
      expect(o.calls).toEqual(ref.calls);
      expect(o.traces).toEqual(ref.traces);
      expect(o.simulations).toBe(cfg.nodes);
    }
    expect(adapter.calls).toEqual(ref.calls);
    expect(adapterMatches).toEqual({ calls: true, nodes: true, move: true });
  }
  return {
    mode,
    asserted: mode === 'replay',
    matchesReference: matches,
    adapter: adapterMatches,
    matchesRecording,
    fingerprints,
    evaluatorCalls: ref.calls.length,
    evaluatedStates: ref.calls.reduce((a, c) => a + c.length, 0),
  };
}

// ---- Timing (plan §5: warm-up, gc between repetitions, seeded rotated order) ----

const METHODS_T1 = ['plain', 'tier1', 'adapter'] as const;
const METHODS_T2 = ['passthrough', 'tier2'] as const;
type Method = (typeof METHODS_T1)[number] | (typeof METHODS_T2)[number];

async function runMethod(cfg: Config, method: Method, makeEvaluator: () => Evaluator): Promise<Record<string, unknown>> {
  switch (method) {
    case 'plain':
      return runRecord(cfg, await runSearch(cfg, makeEvaluator(), 'none', false));
    case 'tier1':
    case 'passthrough':
      return runRecord(cfg, await runSearch(cfg, makeEvaluator(), 'tier1', false));
    case 'tier2':
      return runRecord(cfg, await runSearch(cfg, makeEvaluator(), 'tier2', false));
    case 'adapter': {
      const { totalMs } = await runAdapter(cfg, makeEvaluator(), false);
      return { totalMs };
    }
  }
}

const NUMERIC_SUMMARY_KEYS = [
  'createMs',
  'loopMs',
  'sumRunBatchMs',
  'gatherMs',
  'evaluateMs',
  'postMs',
  'loopCoverage',
  'totalMs',
  'perBatchMedianTgMs',
  'perBatchMedianTgRawMs',
  'tgNegativeCorrectedBatches',
  'unattributedGatherMs',
  'unattributedPostMs',
];

function summarizeReps(reps: readonly Record<string, unknown>[]): Record<string, Summary> {
  const out: Record<string, Summary> = {};
  const pick = (path: (r: Record<string, unknown>) => unknown, name: string) => {
    const values = reps.map(path).filter((v): v is number => typeof v === 'number');
    if (values.length === reps.length && values.length > 0) out[name] = summarize(values);
  };
  for (const key of NUMERIC_SUMMARY_KEYS) pick((r) => r[key], key);
  for (const phase of PHASE_NAMES) pick((r) => (r['phasesMs'] as { corrected?: Record<string, number> } | undefined)?.corrected?.[phase], `corrected.${phase}`);
  for (const f of ['F_core', 'F_extended', 'chessLayerOverSelection']) pick((r) => (r['fractions'] as Record<string, number> | undefined)?.[f], f);
  return out;
}

async function timeConfig(cfg: Config, index: number, mode: EvalMode, makeEvaluator: () => Evaluator) {
  const methods: readonly Method[] = TIER === '1' ? METHODS_T1 : METHODS_T2;
  for (let w = 0; w < SCHEDULE.warmup; w++) for (const m of methods) await runMethod(cfg, m, makeEvaluator);
  const seed = ORDER_SEED + 1009 * RUN + 101 * index + (mode === 'live' ? 7 : 0);
  const orders = measurementOrders(seed, SCHEDULE.reps, methods);
  const reps: Record<string, Record<string, unknown>[]> = Object.fromEntries(methods.map((m) => [m, []]));
  for (const order of orders) {
    for (const m of order) {
      gc();
      reps[m]!.push(await runMethod(cfg, m, makeEvaluator));
    }
  }
  const summaries = Object.fromEntries(methods.map((m) => [m, summarizeReps(reps[m]!)]));
  const med = (m: Method, k: string) => summaries[m]?.[k]?.median ?? NaN;
  const derived: Record<string, number> =
    TIER === '1'
      ? {
          // Acceptance 3: Tier 1 overhead ≤ 3 %
          tier1Overhead: med('tier1', 'loopMs') / med('plain', 'loopMs') - 1,
          // Acceptance 2: worst repetition's |Σ runBatch / loop − 1|
          worstLoopCoverageError: Math.max(...reps['tier1']!.map((r) => Math.abs((r['loopCoverage'] as number) - 1))),
          // P8: adapter time not spent in create or the runBatch loop
          adapterOverheadMs: med('adapter', 'totalMs') - (med('plain', 'createMs') + med('plain', 'loopMs')),
        }
      : {
          // Secondary: the acceptance check (against Tier 1 in its own process) is made by the runner (M2)
          tier2GatherOverheadVsPassthrough: med('tier2', 'gatherMs') / med('passthrough', 'gatherMs') - 1,
        };
  return { orderSeed: seed, orders, summaries, derived, reps };
}

// ---- Report ----

const report: Record<string, unknown> = {
  schema: 'pcz-mcts-bench/2',
  tier: TIER,
  run: RUN,
  smoke: SMOKE,
  evaluator: source.info,
  evalModes: EVAL_MODES,
  node: (globalThis as { process?: { version?: string } }).process?.version ?? null,
  schedule: SCHEDULE,
  seeds: { order: ORDER_SEED, midgame: midgame.seed, midgameMoves: midgame.moves },
  configs: CONFIGS.map(({ key, root, batchSize, nodes, puctName }) => ({ key, root, batchSize, nodes, puct: puctName })),
  recording: null as unknown,
  correctness: [] as unknown[],
  timing: [] as unknown[],
  calibration: null as unknown,
  failures,
};

afterAll(() => {
  if (OUT_DIR === undefined) return;
  fs.mkdirSync(OUT_DIR, { recursive: true });
  if (TIER === 'record') {
    const entries = [...table.entries()]
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
      .map(([key, e]) => [key, [...e.priors.entries()], { w: e.wdl.w, d: e.wdl.d, l: e.wdl.l }] as const);
    const file: RecordingFile = { schema: 'pcz-mcts-recording/1', evaluator: source.info, entries, configs: recordedConfigs };
    fs.writeFileSync(`${OUT_DIR}/recording.json`, JSON.stringify(file));
    return;
  }
  report['recording'] = recordingInfo;
  fs.writeFileSync(`${OUT_DIR}/tier-${TIER}-run${RUN}.json`, JSON.stringify(report));
});

describe.runIf(TIER === 'record')(`batched MCTS replay recording, ${EVALUATOR}`, () => {
  for (const cfg of CONFIGS) it(`records ${cfg.key}`, () => recordConfig(cfg));
});

describe.runIf(TIER === '1' || TIER === '2')(`batched MCTS phase timing, tier ${TIER}, ${EVALUATOR}`, () => {
  if (TIER === '2') {
    it('calibrates the empty-probe cost (plan §5)', () => {
      calibration = calibrateProbe(SMOKE ? 10_000 : 100_000, SMOKE ? 3 : 15);
      report['calibration'] = calibration;
    });
  }
  CONFIGS.forEach((cfg, index) => {
    for (const mode of EVAL_MODES) {
      it(`${cfg.key} [${mode}]`, async () => {
        const start = failures.length;
        const recorded = await recordingFor(cfg);
        const makeEvaluator = mode === 'replay' ? () => timing.replayEvaluator(table) : () => source.evaluator;
        const correctness = await checkCorrectness(cfg, mode, makeEvaluator, recorded);
        (report['correctness'] as unknown[]).push({ config: cfg.key, ...correctness });
        const timed = await timeConfig(cfg, index, mode, makeEvaluator);
        (report['timing'] as unknown[]).push({ config: cfg.key, mode, ...timed });
        expect(failures.slice(start)).toEqual([]);
      });
    }
  });
});
