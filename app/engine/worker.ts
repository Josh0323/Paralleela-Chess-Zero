import { UniformEvaluator, type Evaluator, type ModelEntry, type Search } from '../../src/index.js';
import type { EngineChoice } from '../models';
import { errorMessage, type HostMessage, type WorkerRequest } from './host';
import { loadModelBytes } from './model-cache';
import { createEvaluator, modelSearch } from './registry';
import { searchForStub } from './stubs';

const scope = self as unknown as {
  postMessage(message: HostMessage): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
};

let search: Search | null = null;
let evaluator: Evaluator | null = null;
let current: { requestId: number; flag: { aborted: boolean } } | null = null;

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
  try {
    if (current) current.flag.aborted = true;
    await evaluator?.dispose();
    search = null;
    evaluator = null;
    if (engine.kind === 'model') {
      evaluator = await loadModel(engine.model);
      search = modelSearch;
    } else {
      search = searchForStub(engine.stub);
      evaluator = new UniformEvaluator();
    }
    scope.postMessage({ type: 'ready' });
  } catch (error) {
    scope.postMessage({ type: 'error', message: errorMessage(error) });
  }
}

async function loadModel(model: ModelEntry): Promise<Evaluator> {
  let lastPost = 0;
  const { bytes, fromCache } = await loadModelBytes(model, (loaded, total) => {
    const now = performance.now();
    if (now - lastPost < 100 && loaded < total) return;
    lastPost = now;
    scope.postMessage({ type: 'loadProgress', loaded, total });
  });
  const size = `${(bytes.length / 1e6).toFixed(1)} MB`;
  scope.postMessage({ type: 'log', message: fromCache ? `${model.name} loaded from cache (${size})` : `Downloaded ${model.name} (${size})` });
  return createEvaluator(model, bytes);
}

async function runSearch(request: Extract<WorkerRequest, { type: 'search' }>): Promise<void> {
  const { requestId, start, params } = request;
  if (!search || !evaluator) {
    scope.postMessage({ type: 'error', requestId, message: 'Engine is not ready' });
    return;
  }
  if (current) current.flag.aborted = true;
  const flag = { aborted: false };
  current = { requestId, flag };
  const begin = performance.now();
  try {
    const result = await search(start, params, evaluator, { signal: flag, yieldNow });
    scope.postMessage({ type: 'result', requestId, report: { ...result, timeMs: performance.now() - begin } });
  } catch (error) {
    scope.postMessage({ type: 'error', requestId, message: errorMessage(error) });
  } finally {
    if (current?.requestId === requestId) current = null;
  }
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
