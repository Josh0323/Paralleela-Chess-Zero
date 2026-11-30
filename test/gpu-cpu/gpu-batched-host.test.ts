/**
 * REF-1, HOST-2 (GpuBatchedMcts part) and ARENA-1 over real searches (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.1)
 *
 * REF-1 drives the production host loop of GpuBatchedMcts with CPU reference rounds (oracle picks, kernel semantics) on the
 * recording mock, over the whole G16 grid, and requires the same describe(), evaluator calls, BatchTraces and simulations as
 * BatchedMcts. It isolates the §5.3 round, truncation and restart protocol from the GPU arithmetic.
 * The other tests use the JavaScript kernel model (test/helpers/descend-model.ts). None of them is a claim about real hardware.
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, type Evaluation, type Evaluator, type PuctOptions } from '../../src/index.js';
import { DESCEND_STATUS } from '../../src/gpu/descend.wgsl.js';
import { GpuDescentError } from '../../src/gpu/descent-errors.js';
import { GpuBatchedMcts, gpuBatchedArena, gpuBatchedTreeAccess, type GpuBatchedMctsTestHooks } from '../../src/gpu/gpu-batched.js';
import { BatchedMcts, batchedTreeAccess, type BatchTrace } from '../../src/mcts/batched.js';
import { MctsError } from '../../src/mcts/errors.js';
import { checkTree } from '../../src/mcts/invariants.js';
import { descendModelDispatch } from '../helpers/descend-model.js';
import { checkRound, referenceRoundSource } from '../helpers/descent-reference.js';
import { DESCENT_ROOTS, descentGrid, recordingEvaluator, type DescentConfig } from '../helpers/descent-workloads.js';
import { DEFAULT_LIMITS, MockDevice } from '../helpers/mock-gpu.js';
import { syntheticEvaluator } from '../helpers/timing-evaluator.js';
import { expectMirrorMatchesTree } from '../helpers/arena-check.js';

const PUCT: PuctOptions = { exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0 };

function modelDevice(): MockDevice {
  const device = new MockDevice();
  device.onDispatch = (context) => descendModelDispatch(context);
  return device;
}

async function runToBudget(search: { simulations: number; runBatch(limit: number): Promise<BatchTrace> }, nodes: number, after?: () => Promise<void> | void): Promise<BatchTrace[]> {
  const traces: BatchTrace[] = [];
  while (search.simulations < nodes) {
    traces.push(await search.runBatch(nodes - search.simulations));
    await after?.();
  }
  return traces;
}

async function compare(config: DescentConfig, hooks: GpuBatchedMctsTestHooks, device: MockDevice) {
  const cpuEvaluator = recordingEvaluator();
  const gpuEvaluator = recordingEvaluator();
  const cpu = await BatchedMcts.create(config.root, cpuEvaluator, { puct: config.puct, batchSize: config.batchSize });
  const gpu = await GpuBatchedMcts.create(config.root, gpuEvaluator, { puct: config.puct, batchSize: config.batchSize }, { device: device.asDevice() }, hooks);
  const cpuTraces = await runToBudget(cpu, config.nodes);
  const gpuTraces = await runToBudget(gpu, config.nodes, () => {
    const { root, simulations } = gpuBatchedTreeAccess(gpu);
    checkTree(root, simulations);
  });
  expect(gpu.simulations, config.key).toBe(cpu.simulations);
  expect(gpuTraces, config.key).toEqual(cpuTraces);
  expect(gpuEvaluator.calls, config.key).toEqual(cpuEvaluator.calls);
  expect(gpu.describe(), config.key).toEqual(cpu.describe());
  return { cpu, gpu };
}

describe('REF-1 the production host loop with reference rounds equals BatchedMcts over the G16 grid', () => {
  const totals = { batches: 0, rounds: 0, terminalChildStops: 0, newTerminalTruncations: 0, discardedRecords: 0, collisions: 0, collisionsAfterTruncation: 0 };
  it.each(descentGrid().map((c) => [c.key, c] as const))('%s', async (_, config) => {
    const device = new MockDevice();
    const { gpu } = await compare(config, { roundSource: referenceRoundSource }, device);
    for (const [k, v] of Object.entries(gpu.protocolCounts)) totals[k as keyof typeof totals] += v;
    // The mock never ran a kernel: every round came from the reference
    expect(device.dispatches).toHaveLength(0);
  }, 120_000);

  it('exercised terminal-child stops, new-terminal truncations with discarded records, and collisions', () => {
    expect(totals.terminalChildStops).toBeGreaterThan(0);
    expect(totals.newTerminalTruncations).toBeGreaterThan(0);
    expect(totals.discardedRecords).toBeGreaterThan(0);
    expect(totals.collisions).toBeGreaterThan(0);
  });
});

const modelDivergence = new Map<string, number>();

describe('HOST-2 GpuBatchedMcts on the kernel model', () => {
  it.each(descentGrid({ nodes: [100] }).map((c) => [c.key, c] as const))('equals BatchedMcts, every round checked, arena consistent after every batch (%s)', async (_, config) => {
    const device = modelDevice();
    const failures: string[] = [];
    let divergent = 0;
    const hooks: GpuBatchedMctsTestHooks = {
      afterRound: (info, round) => {
        const check = checkRound({ root: info.root, virtual: info.virtual, options: info.options, tables: info.selection, mirror: info.mirror, round, prefix: info.prefix });
        failures.push(...check.failures);
        divergent += check.steps.filter((s) => !s.agrees).length;
      },
    };
    const { gpu } = await compare(config, hooks, device);
    // Revision 1: with ambiguity resolution the model must be STRICT too (the checker also asserts Lemma A per step)
    expect(failures).toEqual([]);
    modelDivergence.set(config.key, divergent);
    expect(divergent, `${config.key}: divergent steps`).toBe(0);
    const arena = gpuBatchedArena(gpu);
    expectMirrorMatchesTree(arena.mirror, gpuBatchedTreeAccess(gpu).root as never);
    const back = await arena.readBack();
    expect(back.nodes).toEqual(arena.mirror.bytes().nodes);
    expect(back.edges).toEqual(arena.mirror.bytes().edges);
    expect(back.vl.every((b) => b === 0)).toBe(true);
  }, 120_000);

  it('keeps the arena equal to the CPU tree at every sync point, from a small initial capacity', async () => {
    const device = modelDevice();
    const checks: string[] = [];
    const hooks: GpuBatchedMctsTestHooks = {
      beforeRound: async (info) => {
        const back = await info.arena.readBack();
        if (!equalBytes(back.nodes, info.mirror.bytes().nodes) || !equalBytes(back.edges, info.mirror.bytes().edges)) checks.push('tree bytes differ before a round');
        const vl = new Uint32Array(back.vl.slice().buffer);
        for (let s = 0; s < info.mirror.edgeCount; s++) if (vl[s] !== (info.virtual.get(info.mirror.edge(s)!) ?? 0)) checks.push(`vl[${s}] differs before a round`);
      },
    };
    const gpu = await GpuBatchedMcts.create(DESCENT_ROOTS[2]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 16 }, { device: device.asDevice(), initialCapacity: { nodes: 2, edges: 8 } }, hooks);
    await runToBudget(gpu, 300, async () => {
      const arena = gpuBatchedArena(gpu);
      const back = await arena.readBack();
      if (!equalBytes(back.nodes, arena.mirror.bytes().nodes) || !back.vl.every((b) => b === 0)) checks.push('arena differs after a batch');
    });
    expect(checks).toEqual([]);
    expect(gpuBatchedArena(gpu).mirror.nodeCapacity).toBeGreaterThan(2);
  }, 120_000);
});

function equalBytes(a: Uint8Array, b: Uint8Array): boolean {
  return a.byteLength === b.byteLength && a.every((x, i) => x === b[i]);
}

/** Fails exactly the n-th evaluator call (1-based), then recovers */
function flakyEvaluator(failAt: number): Evaluator & { calls: number } {
  const inner = syntheticEvaluator();
  const out = {
    calls: 0,
    async evaluate(states: Parameters<Evaluator['evaluate']>[0]): Promise<readonly Evaluation[]> {
      out.calls++;
      if (out.calls === failAt) throw new Error('flaky evaluator');
      return inner.evaluate(states);
    },
    async dispose() {},
  };
  return out;
}

async function expectGpuError(promise: Promise<unknown>, code: string): Promise<GpuDescentError> {
  let caught: unknown;
  try {
    await promise;
  } catch (error) {
    caught = error;
  }
  expect(caught, `expected GpuDescentError ${code}`).toBeInstanceOf(GpuDescentError);
  expect((caught as GpuDescentError).code).toBe(code);
  return caught as GpuDescentError;
}

describe('HOST-2 failure handling', () => {
  it('an evaluator failure behaves exactly as in BatchedMcts, and both searches continue identically', async () => {
    for (const failAt of [2, 5]) {
      const root = DESCENT_ROOTS[5]![1];
      const cpu = await BatchedMcts.create(root, flakyEvaluator(failAt), { puct: PUCT, batchSize: 16 });
      const device = modelDevice();
      const gpu = await GpuBatchedMcts.create(root, flakyEvaluator(failAt), { puct: PUCT, batchSize: 16 }, { device: device.asDevice() });
      for (let i = 0; i < 8; i++) {
        let cpuError: unknown = null;
        let gpuError: unknown = null;
        const a = await cpu.runBatch().catch((e) => ((cpuError = e), null));
        const b = await gpu.runBatch().catch((e) => ((gpuError = e), null));
        expect(b).toEqual(a);
        expect((gpuError as MctsError | null)?.code).toBe((cpuError as MctsError | null)?.code);
        expect(gpu.describe()).toEqual(cpu.describe());
        expect(gpu.simulations).toBe(cpu.simulations);
        const arena = gpuBatchedArena(gpu);
        const back = await arena.readBack();
        expect(back.nodes).toEqual(arena.mirror.bytes().nodes);
        expect(back.vl.every((x) => x === 0)).toBe(true);
      }
      expect(gpu.failure).toBeNull();
      const { root: tree, simulations } = batchedTreeAccess(cpu);
      checkTree(tree, simulations);
    }
  });

  it.each(['lost', 'map', 'submit', 'kernel', 'walk'] as const)('a GPU failure (%s) poisons the search without committing the failed round', async (fault) => {
    const device = modelDevice();
    let rounds = 0;
    const hooks: GpuBatchedMctsTestHooks =
      fault === 'walk'
        ? { roundSource: async (info) => (++rounds === 1 ? referenceRoundSource(info) : { ...(await referenceRoundSource(info)), paths: new Uint32Array(info.pathCapacity).fill(123456) }) }
        : {};
    const gpu = await GpuBatchedMcts.create(DESCENT_ROOTS[1]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 16 }, { device: device.asDevice() }, hooks);
    await gpu.runBatch();
    const before = { view: gpu.describe(), simulations: gpu.simulations };
    if (fault === 'lost') device.lose();
    if (fault === 'map') device.failMap = 'mock map failure';
    if (fault === 'submit') device.failAt = { call: 'submit', filter: 'validation', message: 'mock validation' };
    if (fault === 'kernel') device.onDispatch = (context) => {
      descendModelDispatch(context);
      new DataView(context.bindings.get(7)!.data.buffer).setUint32(0, 13, true);
    };
    await Promise.resolve();
    const code = { lost: 'device-lost', map: 'readback-failed', submit: 'webgpu-error', kernel: 'kernel-status', walk: 'invalid-walk' }[fault];
    await expectGpuError(gpu.runBatch(), code);
    expect(gpu.failure?.code).toBe(code);
    expect(gpu.describe()).toEqual(before.view);
    expect(gpu.simulations).toBe(before.simulations);
    await expectGpuError(gpu.runBatch(), 'gpu-failed');
    expect(gpu.greedyAction()).toBeTypeOf('string');
  });

  it('bound violations are raised before any GPU write and leave the search usable', async () => {
    const device = modelDevice();
    const gpu = await GpuBatchedMcts.create(DESCENT_ROOTS[0]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 16 }, { device: device.asDevice(), maxDepth: 3 });
    let error: unknown = null;
    while (error === null) {
      const writes = device.created.reduce((n, b) => n + b.writes.length, 0);
      const before = gpu.describe();
      await gpu.runBatch().catch((e) => (error = e));
      if (error !== null) {
        expect(error).toBeInstanceOf(GpuDescentError);
        expect((error as GpuDescentError).code).toBe('bound-exceeded');
        expect(device.created.reduce((n, b) => n + b.writes.length, 0)).toBe(writes);
        expect(gpu.describe()).toEqual(before);
      }
    }
    expect(gpu.failure).toBeNull();
    await expectGpuError(gpu.runBatch(), 'bound-exceeded');
  });

  it('a capacity beyond the storage binding size is refused at creation', async () => {
    const device = new MockDevice({ ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 4096 });
    await expectGpuError(GpuBatchedMcts.create(DESCENT_ROOTS[0]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 4 }, { device: device.asDevice() }), 'capacity-exceeded');
  });

  it('rejects reentrant batches, and use after dispose, like BatchedMcts', async () => {
    const device = modelDevice();
    const gpu = await GpuBatchedMcts.create(DESCENT_ROOTS[0]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 4 }, { device: device.asDevice() });
    const first = gpu.runBatch();
    await expect(gpu.runBatch()).rejects.toMatchObject({ code: 'reentrant-call' });
    await first;
    gpu.dispose();
    gpu.dispose();
    await expectGpuError(gpu.runBatch(), 'disposed');
    expect(gpu.describe().edges.length).toBeGreaterThan(0);
  });

  it('validates options with the BatchedMcts errors, then the GPU options', async () => {
    const device = modelDevice().asDevice();
    const root = DESCENT_ROOTS[0]![1];
    const create = (overrides: Record<string, unknown>) =>
      GpuBatchedMcts.create((overrides['root'] ?? root) as never, (overrides['evaluator'] ?? syntheticEvaluator()) as never, (overrides['options'] ?? { puct: PUCT, batchSize: 4 }) as never, (overrides['gpu'] ?? { device }) as never);
    for (const bad of [{ root: 'start' }, { evaluator: {} }, { options: { batchSize: 4 } }, { options: { puct: PUCT, batchSize: 0 } }]) {
      await expect(create(bad)).rejects.toMatchObject({ name: 'MctsError', code: 'invalid-options' });
    }
    for (const bad of [{ options: { puct: PUCT, batchSize: 257 } }, { gpu: {} }, { gpu: { device, maxDepth: 0 } }, { gpu: { device, maxDepth: 1025 } }]) {
      await expectGpuError(create(bad), 'invalid-options');
    }
    const mate = DESCENT_ROOTS[3]![1].play('d8h4');
    const finished = await GpuBatchedMcts.create(mate, syntheticEvaluator(), { puct: PUCT, batchSize: 4 }, { device });
    await expect(finished.runBatch()).rejects.toMatchObject({ code: 'terminal-root' });
    const search = await create({});
    await expect(search.runBatch(0)).rejects.toMatchObject({ code: 'invalid-budget' });
  });
});

// ---- Revision 1 (§17.8): REF-2 and HOST-3 ----

function hashText(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Declares about one non-forced step in three ambiguous, deterministically per search */
function injector() {
  let calls = 0;
  return (walk: number, node: { state: { history(): readonly string[] } }, depth: number) => hashText(`${node.state.history().join(' ')}|${walk}|${depth}|${calls++}`) % 3 === 0;
}

describe('REF-2 ambiguity resolution in the production host loop equals BatchedMcts over the G16 grid', () => {
  const totals = { ambiguityResolutions: 0, resolutionsAfterRestart: 0, ambiguityIgnoredAfterTruncation: 0, forcedPrefixRounds: 0, maxResolutionsPerWalk: 0, withVirtualLoss: 0, noCommitViolations: 0 };
  it.each(descentGrid().map((c) => [c.key, c] as const))('%s', async (_, config) => {
    const device = new MockDevice();
    const inject = injector();
    let search: GpuBatchedMcts | null = null;
    let simulationsAtAmbiguity: number | null = null;
    const hooks: GpuBatchedMctsTestHooks = {
      roundSource: (info) => referenceRoundSource(info, inject),
      beforeRound: (info) => {
        // Nothing is committed when an ambiguity is resolved: the resumed round starts from the same simulation count
        if (simulationsAtAmbiguity !== null && info.prefix.length > 0 && search !== null && search.simulations !== simulationsAtAmbiguity) totals.noCommitViolations++;
        simulationsAtAmbiguity = null;
      },
      afterRound: (info, round) => {
        if (round.status.code === DESCEND_STATUS.AMBIGUOUS) {
          if (info.virtual.size > 0 || round.records.length > 0) totals.withVirtualLoss++;
          if (round.records.length === 0) simulationsAtAmbiguity = search?.simulations ?? null;
        }
      },
    };
    const cpuEvaluator = recordingEvaluator();
    const gpuEvaluator = recordingEvaluator();
    const cpu = await BatchedMcts.create(config.root, cpuEvaluator, { puct: config.puct, batchSize: config.batchSize });
    search = await GpuBatchedMcts.create(config.root, gpuEvaluator, { puct: config.puct, batchSize: config.batchSize }, { device: device.asDevice() }, hooks);
    const cpuTraces = await runToBudget(cpu, config.nodes);
    const gpuTraces = await runToBudget(search, config.nodes, () => {
      const { root, simulations } = gpuBatchedTreeAccess(search!);
      checkTree(root, simulations);
    });
    expect(gpuTraces, config.key).toEqual(cpuTraces);
    expect(gpuEvaluator.calls, config.key).toEqual(cpuEvaluator.calls);
    expect(search.describe(), config.key).toEqual(cpu.describe());
    expect(search.simulations).toBe(cpu.simulations);
    const c = search.protocolCounts;
    for (const k of ['ambiguityResolutions', 'resolutionsAfterRestart', 'ambiguityIgnoredAfterTruncation', 'forcedPrefixRounds'] as const) totals[k] += c[k];
    totals.maxResolutionsPerWalk = Math.max(totals.maxResolutionsPerWalk, c.maxResolutionsPerWalk);
  }, 120_000);

  it('exercised resolution with virtual loss, after a terminal restart, after truncation, and twice within one walk', async () => {
    const out = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env['PCZ_REF2_OUT'];
    if (out !== undefined) ((await import('node:' + 'fs')) as { writeFileSync(p: string, d: string): void }).writeFileSync(out, JSON.stringify(totals));
    expect(totals.ambiguityResolutions).toBeGreaterThan(0);
    expect(totals.withVirtualLoss).toBeGreaterThan(0);
    expect(totals.resolutionsAfterRestart).toBeGreaterThan(0);
    expect(totals.ambiguityIgnoredAfterTruncation).toBeGreaterThan(0);
    expect(totals.maxResolutionsPerWalk).toBeGreaterThanOrEqual(2);
    expect(totals.forcedPrefixRounds).toBe(totals.ambiguityResolutions);
    expect(totals.noCommitViolations).toBe(0);
  });
});

describe('HOST-3 ambiguity protocol', () => {
  it('poisons the search when the kernel reports ambiguity inside the forced prefix it was given', async () => {
    const device = modelDevice();
    let rounds = 0;
    const gpu = await GpuBatchedMcts.create(DESCENT_ROOTS[0]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 4 }, { device: device.asDevice() }, {
      roundSource: async (info) => {
        rounds++;
        // Always ambiguous at the root, even when the host forces the first step: a non-advancing kernel
        const r = await referenceRoundSource(info, () => true);
        return { ...r, records: [], status: { code: DESCEND_STATUS.AMBIGUOUS, walksProduced: 0, failNode: 0, failDetail: 0 } };
      },
    });
    await expectGpuError(gpu.runBatch(), 'kernel-status');
    expect(rounds).toBe(2);
    expect(gpu.simulations).toBe(0);
    await expectGpuError(gpu.runBatch(), 'gpu-failed');
  });

  it('writes the forced prefix into the paths buffer before the dispatch, and the kernel model follows it', async () => {
    const device = modelDevice();
    const gpu = await GpuBatchedMcts.create(DESCENT_ROOTS[5]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 1 }, { device: device.asDevice() });
    const cpu = await BatchedMcts.create(DESCENT_ROOTS[5]![1], syntheticEvaluator(), { puct: PUCT, batchSize: 1 });
    await runToBudget(gpu, 100);
    await runToBudget(cpu, 100);
    expect(gpu.protocolCounts.ambiguityResolutions).toBeGreaterThan(0);
    expect(device.created.filter((b) => b.label === 'pcz-descend-paths' && b.writes.includes('writeBuffer')).length).toBe(gpu.protocolCounts.forcedPrefixRounds);
    expect(gpu.describe()).toEqual(cpu.describe());
  });
});
