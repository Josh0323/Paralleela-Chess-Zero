import { ChessState, Connect4State, puctSearch, type Search, type SearchOptions, type SearchParams, type SearchProgress, type SearchResult } from '../../src/index.js';
import type { GameState } from '../../src/engine/game.js';
import { CHESS_PMCTS } from '../../src/gpu/chess/pmcts.js';
import { CONNECT4_PMCTS } from '../../src/gpu/connect4/pmcts.js';
import type { GpuPmctsGame } from '../../src/gpu/pmcts/kernels.js';
import { createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import { createCpuPmctsSearch } from '../../src/pmcts/search.js';
import type { AppModel, Device, EngineChoice, SearchMode } from '../models';
import { createEvaluator, type EngineEvaluator, type LoadedEvaluator } from './evaluator';
import { errorMessage, type HostMessage, type PositionRequest, type WorkerRequest } from './host';
import { loadModelBytes } from './model-cache';

const scope = self as unknown as {
  postMessage(message: HostMessage): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
};

// PMCTS runs entirely on the GPU when the network is on a device it can share (chess's custom kernels, or ONNX Runtime's WebGPU
// backend for Connect 4); otherwise on the CPU
const cpuPmcts = createCpuPmctsSearch();
function pmctsSearch<S extends GameState>(game: GpuPmctsGame<S>): Search<S> {
  return (root, params, evaluator, options) => {
    const resident = (evaluator as EngineEvaluator<S>).resident;
    return (resident ? createGpuPmctsSearch(game, resident) : cpuPmcts)(root, params, evaluator, options);
  };
}

// params.batchSize picks serial PUCT (1, or omitted) vs batched with virtual loss
const chessSearches: Record<SearchMode, Search<ChessState>> = { mcts: puctSearch, pmcts: pmctsSearch(CHESS_PMCTS) };
const connect4Searches: Record<SearchMode, Search<Connect4State>> = { mcts: puctSearch, pmcts: pmctsSearch(CONNECT4_PMCTS) };

function search(position: PositionRequest, params: SearchParams, mode: SearchMode, options: SearchOptions): Promise<SearchResult> {
  if (!loaded) throw new Error('Engine is not ready');
  if (position.game !== loaded.game) throw new Error(`The loaded network plays ${loaded.game}, not ${position.game}`);
  if (position.game === 'chess' && loaded.game === 'chess') {
    return chessSearches[mode](ChessState.fromSnapshot(position.start), params, loaded.evaluator, options);
  }
  if (position.game === 'connect4' && loaded.game === 'connect4') {
    return connect4Searches[mode](Connect4State.fromMoves(position.moves), params, loaded.evaluator, options);
  }
  throw new Error(`Unknown game ${position.game}`);
}

let loaded: LoadedEvaluator | null = null;
let current: { requestId: number; flag: { aborted: boolean } } | null = null;

// The network runs one inference at a time (ORT's WebGPU session rejects an overlapping run with "Session already started"),
// so a search or reload starts only once the work before it has finished; an aborted search ends after its in-flight evaluation
let queue: Promise<void> = Promise.resolve();
function exclusive(task: () => Promise<void>): Promise<void> {
  const run = queue.then(task);
  queue = run.catch(() => undefined);
  return run;
}

// A MessageChannel round trip lets queued messages (like 'stop') run; throttled to one real yield per 8 ms
const channel = new MessageChannel();
const waiting: (() => void)[] = [];
channel.port1.onmessage = () => waiting.shift()?.();
let lastYield = performance.now();

function yieldNow(): Promise<void> {
  if (performance.now() - lastYield < 8) return Promise.resolve();
  return new Promise((resolve) => {
    waiting.push(() => {
      lastYield = performance.now();
      resolve();
    });
    channel.port2.postMessage(null);
  });
}

async function init(engine: EngineChoice): Promise<void> {
  scope.postMessage({ type: 'loading' });
  if (current) current.flag.aborted = true;
  await exclusive(async () => {
    try {
      await loaded?.evaluator.dispose();
      loaded = null;
      const next = await loadModel(engine.model, engine.device);
      loaded = next.loaded;
      scope.postMessage({ type: 'ready', device: next.device });
    } catch (error) {
      scope.postMessage({ type: 'error', message: errorMessage(error) });
    }
  });
}

async function loadModel(model: AppModel, device: Device): Promise<{ loaded: LoadedEvaluator; device: Device }> {
  let lastPost = 0;
  const { bytes, fromCache } = await loadModelBytes(model, (loaded, total) => {
    const now = performance.now();
    if (now - lastPost < 100 && loaded < total) return;
    lastPost = now;
    scope.postMessage({ type: 'loadProgress', loaded, total });
  });
  const size = `${(bytes.length / 1e6).toFixed(1)} MB`;
  scope.postMessage({ type: 'log', message: fromCache ? `${model.name} loaded from cache (${size})` : `Downloaded ${model.name} (${size})` });
  if (device === 'gpu') {
    try {
      const log = (message: string) => scope.postMessage({ type: 'log', message });
      return { loaded: await createEvaluator(model, bytes, 'gpu', log), device: 'gpu' };
    } catch (error) {
      scope.postMessage({ type: 'log', message: `WebGPU failed (${errorMessage(error)}), running on the CPU instead` });
    }
  }
  return { loaded: await createEvaluator(model, bytes, 'cpu'), device: 'cpu' };
}

// Every search gets a reply, even one stopped before it started, because the host restarts a worker that leaves a stop unanswered
async function runSearch(request: Extract<WorkerRequest, { type: 'search' }>): Promise<void> {
  const { requestId, position, params, mode } = request;
  if (current) current.flag.aborted = true;
  const flag = { aborted: false };
  current = { requestId, flag };
  await exclusive(async () => {
    try {
      if (flag.aborted) throw new Error('Search was stopped before it started');
      const begin = performance.now();
      const onProgress = (progress: SearchProgress) => {
        if (flag.aborted) return;
        scope.postMessage({ type: 'progress', requestId, report: { ...progress, timeMs: performance.now() - begin } });
      };
      const result = await search(position, params, mode, { signal: flag, yieldNow, onProgress });
      scope.postMessage({ type: 'result', requestId, report: { ...result, timeMs: performance.now() - begin } });
    } catch (error) {
      scope.postMessage({ type: 'error', requestId, message: errorMessage(error) });
    } finally {
      if (current?.requestId === requestId) current = null;
    }
  });
}

scope.onmessage = (event) => {
  const message = event.data;
  switch (message.type) {
    case 'init':
      void init(message.engine);
      break;
    case 'search':
      void runSearch(message);
      break;
    case 'stop':
      if (current?.requestId === message.requestId) current.flag.aborted = true;
      break;
  }
};
