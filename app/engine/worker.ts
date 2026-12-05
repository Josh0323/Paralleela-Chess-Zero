import { ChessState, puctSearch, type Evaluator, type ModelEntry, type Search, type SearchProgress } from '../../src/index.js';
import { createGpuPmctsSearch } from '../../src/gpu/pmcts-search.js';
import { createCpuPmctsSearch } from '../../src/pmcts/search.js';
import type { Device, EngineChoice, SearchMode } from '../models';
import { createEvaluator, type EngineEvaluator } from './evaluator';
import { errorMessage, type HostMessage, type WorkerRequest } from './host';
import { loadModelBytes } from './model-cache';

const scope = self as unknown as {
  postMessage(message: HostMessage): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
};

// PMCTS runs entirely on the GPU when the custom kernels hold the network on a device it can share; otherwise on the CPU
const cpuPmcts = createCpuPmctsSearch();
const pmctsSearch: Search<ChessState> = (root, params, evaluator, options) => {
  const resident = (evaluator as EngineEvaluator).resident;
  return (resident ? createGpuPmctsSearch(resident) : cpuPmcts)(root, params, evaluator, options);
};

const modelSearches: Record<SearchMode, Search<ChessState>> = {
  // params.batchSize picks serial PUCT (1, or omitted) vs batched with virtual loss
  mcts: puctSearch,
  pmcts: pmctsSearch,
};

let evaluator: Evaluator<ChessState> | null = null;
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
      await evaluator?.dispose();
      evaluator = null;
      const loaded = await loadModel(engine.model, engine.device);
      evaluator = loaded.evaluator;
      scope.postMessage({ type: 'ready', device: loaded.device });
    } catch (error) {
      scope.postMessage({ type: 'error', message: errorMessage(error) });
    }
  });
}

async function loadModel(model: ModelEntry, device: Device): Promise<{ evaluator: Evaluator<ChessState>; device: Device }> {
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
      return { evaluator: await createEvaluator(model, bytes, 'gpu', log), device: 'gpu' };
    } catch (error) {
      scope.postMessage({ type: 'log', message: `WebGPU failed (${errorMessage(error)}), running on the CPU instead` });
    }
  }
  return { evaluator: await createEvaluator(model, bytes, 'cpu'), device: 'cpu' };
}

// Every search gets a reply, even one stopped before it started, because the host restarts a worker that leaves a stop unanswered
async function runSearch(request: Extract<WorkerRequest, { type: 'search' }>): Promise<void> {
  const { requestId, start, params, mode } = request;
  if (current) current.flag.aborted = true;
  const flag = { aborted: false };
  current = { requestId, flag };
  await exclusive(async () => {
    try {
      if (flag.aborted) throw new Error('Search was stopped before it started');
      if (!evaluator) throw new Error('Engine is not ready');
      const begin = performance.now();
      const onProgress = (progress: SearchProgress) => {
        if (flag.aborted) return;
        scope.postMessage({ type: 'progress', requestId, report: { ...progress, timeMs: performance.now() - begin } });
      };
      const result = await modelSearches[mode](ChessState.fromSnapshot(start), params, evaluator, { signal: flag, yieldNow, onProgress });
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
