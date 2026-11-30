/**
 * The real worker module driving the serial CPU PUCT search through the worker protocol
 * worker.ts reads `self` and creates its yield channel at import, so each test imports a fresh copy behind a fake scope
 *
 * Mid-search messages: in a browser, a 'stop' posted by the page is its own task and runs during the worker's yieldNow round trip
 * Node drains MessagePort messages posted during its own dispatch in one batch, so timers and other input starve during a search
 * (verified separately: a 5 ms timer never fires during 600 ms of MessageChannel ping-pong)
 * To model the browser, the channel below delivers a queued request at a chosen real yield, before the yield resolves
 * Everything else is the real worker: its yieldNow throttle, abort flag, request bookkeeping and result mapping
 * The real-browser behavior is checked by hand in the smoke test, not here
 * The model download and ONNX network are replaced by UniformEvaluator; the searches are the app's real ones
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ChessState, PMCTS_V4_TABLE1_PUCT, createSerialPuctSearch, type ChessStateSnapshot } from '../../src/index.js';
import { UniformEvaluator } from '../../test/helpers/uniform-evaluator.js';
import type { SearchParams } from '../../src/engine/contract.js';
import type { ModelEntry } from '../../src/engine/contract.js';
import type { HostMessage, WorkerRequest } from './host';

// The parameters app/game.ts sends; only nodes and seed vary there
function params(nodes: number, seed = 1): SearchParams {
  return { algorithm: 'puct', backend: 'cpu', nodes, exploration: PMCTS_V4_TABLE1_PUCT, unvisitedValue: 0, moveTemperature: 0, seed };
}

vi.mock('./model-cache', () => ({ loadModelBytes: async () => ({ bytes: new Uint8Array(1), fromCache: true }) }));
const evaluators = vi.hoisted(() => ({ make: null as null | (() => unknown) }));
vi.mock('./registry', () => ({ createEvaluator: async () => evaluators.make?.() ?? new UniformEvaluator() }));

// Like ORT's WebGPU session: each evaluation takes real time, and an overlapping one fails
class ExclusiveEvaluator extends UniformEvaluator {
  #busy = false;
  override async evaluate(states: Parameters<UniformEvaluator['evaluate']>[0]) {
    if (this.#busy) throw new Error('Session already started');
    this.#busy = true;
    try {
      await new Promise((resolve) => setTimeout(resolve, 2));
      return await super.evaluate(states);
    } finally {
      this.#busy = false;
    }
  }
}

const MODEL: ModelEntry = { id: 'test', name: 'Test', url: 'http://localhost/test.onnx', bytes: 1, sha256: '0'.repeat(64) };
const ENGINE = { model: MODEL, device: 'cpu' } as const;

const MIDDLEGAME = 'r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9';

interface FakeScope {
  posted: HostMessage[];
  postMessage(message: HostMessage): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
}

let scope: FakeScope;
let yields = 0;
let scheduled: { atYield: number; request: WorkerRequest }[] = [];
let channels: MessageChannel[] = [];
const RealMessageChannel = globalThis.MessageChannel;

/** A real MessageChannel whose port1 handler first delivers any request scheduled for this yield */
class InterleavingChannel {
  readonly port1: { onmessage: ((event: MessageEvent) => void) | null };
  readonly port2: MessagePort;

  constructor() {
    const real = new RealMessageChannel();
    channels.push(real);
    this.port2 = real.port2;
    this.port1 = {
      set onmessage(handler: ((event: MessageEvent) => void) | null) {
        real.port1.onmessage = (event) => {
          yields++;
          const due = scheduled.filter((entry) => entry.atYield <= yields);
          scheduled = scheduled.filter((entry) => entry.atYield > yields);
          for (const entry of due) send(entry.request);
          handler?.(event);
        };
      },
      get onmessage() {
        return null;
      },
    };
  }
}

beforeEach(async () => {
  yields = 0;
  scheduled = [];
  scope = {
    posted: [],
    postMessage(message) {
      this.posted.push(message);
    },
    onmessage: null,
  };
  vi.stubGlobal('self', scope);
  vi.stubGlobal('MessageChannel', InterleavingChannel);
  vi.resetModules();
  await import('./worker');
});

afterEach(() => {
  evaluators.make = null;
  vi.unstubAllGlobals();
  for (const channel of channels) channel.port1.close();
  channels = [];
});

function send(request: WorkerRequest): void {
  scope.onmessage!({ data: request } as MessageEvent<WorkerRequest>);
}

/** Delivers the request during the worker's n-th real yield from now, as a browser would deliver a message queued mid-search */
function sendAtYield(n: number, request: WorkerRequest): void {
  scheduled.push({ atYield: yields + n, request });
}

async function initEngine(): Promise<void> {
  send({ type: 'init', engine: ENGINE });
  await vi.waitFor(() => expect(scope.posted.at(-1)?.type).toBe('ready'));
}

async function replyFor(requestId: number, timeout = 10_000): Promise<HostMessage> {
  return vi.waitFor(
    () => {
      const reply = scope.posted.find((m) => (m.type === 'result' || m.type === 'error') && m.requestId === requestId);
      if (!reply) throw new Error(`no reply for request ${requestId} yet`);
      return reply;
    },
    { timeout, interval: 5 },
  );
}

async function resultFor(requestId: number, timeout?: number): Promise<Extract<HostMessage, { type: 'result' }>> {
  const reply = await replyFor(requestId, timeout);
  if (reply.type !== 'result') throw new Error(`request ${requestId} failed: ${JSON.stringify(reply)}`);
  return reply;
}

const snapshot = (fen?: string): ChessStateSnapshot => (fen ? ChessState.fromFen(fen) : ChessState.initial()).snapshot();

describe('worker: CPU PUCT engine', () => {
  it('initializes with a loading, ready sequence', async () => {
    await initEngine();
    expect(scope.posted.map((m) => m.type).filter((type) => type !== 'log')).toEqual(['loading', 'ready']);
  });

  it('answers a search with the exact SearchResult of createSerialPuctSearch on UniformEvaluator, plus timeMs', async () => {
    await initEngine();
    const start = snapshot();
    send({ type: 'search', requestId: 1, start, params: params(100) });
    const { report } = await resultFor(1);

    const direct = await createSerialPuctSearch()(start, params(100), new UniformEvaluator());
    const { timeMs, ...result } = report;
    expect(result).toEqual(direct);
    expect(timeMs).toBeGreaterThan(0);
    expect(report.stopReason).toBe('budget');
    expect(report.nodes).toBe(100);
    expect(ChessState.initial().legalMoveIds()).toContain(report.move);
    expect(report.children.map((c) => c.move).sort()).toEqual([...ChessState.initial().legalMoveIds()].sort());
    expect(report.children[0]!.move).toBe(report.move);
  });

  it('is deterministic: the same position and budget give the same report regardless of seed', async () => {
    await initEngine();
    const start = snapshot(MIDDLEGAME);
    send({ type: 'search', requestId: 1, start, params: params(50, 1) });
    const first = await resultFor(1);
    send({ type: 'search', requestId: 2, start, params: params(50, 999) });
    const second = await resultFor(2);
    const strip = ({ timeMs: _t, ...rest }: typeof first.report) => rest;
    expect(strip(second.report)).toEqual(strip(first.report));
  });

  it('stops a running search at its next yield, reporting aborted with fewer nodes', async () => {
    await initEngine();
    let stoppedAt = 0;
    const stopAtYield = 3;
    sendAtYield(stopAtYield, { type: 'stop', requestId: 7 });
    send({ type: 'search', requestId: 7, start: snapshot(MIDDLEGAME), params: params(800) });
    await vi.waitFor(() => expect(yields).toBeGreaterThanOrEqual(stopAtYield), { timeout: 5000, interval: 1 });
    stoppedAt = performance.now();
    const { report } = await resultFor(7);
    const latency = performance.now() - stoppedAt;

    expect(report.stopReason).toBe('aborted');
    expect(report.nodes).toBeGreaterThan(0);
    expect(report.nodes).toBeLessThan(800);
    expect(ChessState.fromFen(MIDDLEGAME).legalMoveIds()).toContain(report.move);
    expect(report.children[0]!.move).toBe(report.move);
    // The host's kill timer is 1000 ms; the stop lands at the very next simulation boundary, far inside it
    expect(latency).toBeLessThan(250);
  });

  it('ignores a stop for a request that is not running', async () => {
    await initEngine();
    send({ type: 'search', requestId: 1, start: snapshot(), params: params(30) });
    send({ type: 'stop', requestId: 99 });
    expect((await resultFor(1)).report.stopReason).toBe('budget');
  });

  it('aborts the previous search when a new one replaces it, and answers each under its own request id', async () => {
    await initEngine();
    sendAtYield(2, { type: 'search', requestId: 2, start: snapshot(), params: params(20) });
    send({ type: 'search', requestId: 1, start: snapshot(MIDDLEGAME), params: params(800) });

    const [old, next] = await Promise.all([resultFor(1), resultFor(2)]);
    expect(old.report.stopReason).toBe('aborted');
    expect(next.report.stopReason).toBe('budget');
    expect(next.report.nodes).toBe(20);
    expect(ChessState.initial().legalMoveIds()).toContain(next.report.move);
  });

  it('starts a replacing search only after the aborted one finishes its evaluation, so evaluations never overlap', async () => {
    evaluators.make = () => new ExclusiveEvaluator();
    await initEngine();
    send({ type: 'search', requestId: 1, start: snapshot(MIDDLEGAME), params: params(800) });
    // Arrives while search 1 awaits an evaluation, as a page message does during a GPU inference
    await new Promise((resolve) => setTimeout(resolve, 20));
    send({ type: 'stop', requestId: 1 });
    send({ type: 'search', requestId: 2, start: snapshot(), params: params(10) });
    send({ type: 'stop', requestId: 2 });
    send({ type: 'search', requestId: 3, start: snapshot(), params: params(10) });

    expect((await resultFor(1)).report.stopReason).toBe('aborted');
    const skipped = await replyFor(2);
    expect(skipped.type === 'error' && skipped.message).toMatch(/stopped before it started/);
    expect((await resultFor(3)).report.stopReason).toBe('budget');
  });

  it('aborts an in-flight search when the engine is re-initialized', async () => {
    await initEngine();
    sendAtYield(2, { type: 'init', engine: ENGINE });
    send({ type: 'search', requestId: 3, start: snapshot(MIDDLEGAME), params: params(800) });
    expect((await resultFor(3)).report.stopReason).toBe('aborted');
    // Both inits completed; the aborted result may arrive after the second 'ready', and the host drops it as stale
    expect(scope.posted.map((m) => m.type).filter((type) => type !== 'result' && type !== 'log')).toEqual(['loading', 'ready', 'loading', 'ready']);
  });

  it('reports a finished game as an error for that request instead of a move', async () => {
    await initEngine();
    const mated = snapshot('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3');
    send({ type: 'search', requestId: 4, start: mated, params: params(10) });
    const reply = await replyFor(4);
    expect(reply.type).toBe('error');
    if (reply.type === 'error') expect(reply.message).toMatch(/finished game/);
  });

  it('answers a single legal move as only-move without searching', async () => {
    await initEngine();
    // The b2 queen checks the a1 king and covers a2 and b1, so Kxb2 is the only legal move
    const forced = 'k7/8/8/8/8/8/1q6/K7 w - - 0 1';
    expect(ChessState.fromFen(forced).legalMoveIds()).toHaveLength(1);
    send({ type: 'search', requestId: 5, start: snapshot(forced), params: params(100) });
    const { report } = await resultFor(5);
    expect(report.stopReason).toBe('only-move');
    expect(report.move).toBe('a1b2');
    expect(report.nodes).toBe(0);
  });
});

describe('worker: policy only', () => {
  it('plays the highest-prior move from one evaluation, listing every legal move unvisited', async () => {
    await initEngine();
    send({ type: 'search', requestId: 1, start: snapshot(), params: params(100), mode: 'policy' });
    const { report } = await resultFor(1);
    expect(report.nodes).toBe(0);
    expect(report.children.every((child) => child.visits === 0)).toBe(true);
    expect(report.children).toHaveLength(20);
    // Uniform priors tie, so the smallest MoveId wins
    expect(report.move).toBe('a2a3');
    expect(report.rootWdl).not.toBeNull();
  });
});
