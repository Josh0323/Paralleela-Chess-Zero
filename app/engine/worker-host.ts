import { absoluteModelUrl, type EngineChoice } from '../models';
import type { EngineHost, HostMessage, WorkerRequest } from './host';

const STOP_TIMEOUT_MS = 1000;

export function createWorkerHost(onMessage: (message: HostMessage) => void): EngineHost {
  let worker: Worker | null = null;
  let engine: EngineChoice | null = null;
  let killTimer: ReturnType<typeof setTimeout> | undefined;
  const inFlight = new Set<number>();
  const stopping = new Set<number>();

  // Always async, so the game never handles a host message in the middle of its own dispatch
  const emit = (message: HostMessage): void => queueMicrotask(() => onMessage(message));
  const post = (request: WorkerRequest): void => worker?.postMessage(request);

  function clearKillTimer(): void {
    clearTimeout(killTimer);
    killTimer = undefined;
  }

  function shutdown(): void {
    worker?.terminate();
    worker = null;
    inFlight.clear();
    stopping.clear();
    clearKillTimer();
  }

  function spawn(): void {
    shutdown();
    const next = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    let started = false;
    next.onmessage = (event: MessageEvent<HostMessage>) => {
      started = true;
      if (next === worker) receive(event.data);
    };
    next.onerror = (event) => {
      if (next !== worker) return;
      event.preventDefault();
      shutdown();
      emit({
        type: 'error',
        message: started
          ? `Engine worker crashed: ${event.message || 'unknown error'}`
          : 'Engine worker failed to start (offline, or its script failed to load)',
      });
    };
    worker = next;
  }

  function receive(message: HostMessage): void {
    if (message.type === 'result' || (message.type === 'error' && message.requestId !== undefined)) {
      const id = message.requestId!;
      inFlight.delete(id);
      if (stopping.delete(id)) {
        if (stopping.size === 0) clearKillTimer();
        return;
      }
    }
    // A progress tick for a request that was stopped, or already answered, is stale
    if (message.type === 'progress' && (stopping.has(message.requestId) || !inFlight.has(message.requestId))) return;
    emit(message);
  }

  function restart(): void {
    if (!engine) return;
    spawn();
    emit({ type: 'loading' });
    post({ type: 'init', engine });
  }

  return {
    init(next) {
      engine = { ...next, model: { ...next.model, url: absoluteModelUrl(next.model) } };
      spawn();
      post({ type: 'init', engine });
    },

    search(requestId, position, params, mode) {
      if (!worker) {
        emit({ type: 'error', requestId, message: 'Engine is not running' });
        return;
      }
      inFlight.add(requestId);
      post({ type: 'search', requestId, position, params, mode });
    },

    stop(requestId) {
      if (!inFlight.has(requestId)) return;
      stopping.add(requestId);
      post({ type: 'stop', requestId });
      killTimer ??= setTimeout(() => {
        emit({ type: 'log', message: `Engine did not stop within ${STOP_TIMEOUT_MS} ms; restarting it` });
        restart();
      }, STOP_TIMEOUT_MS);
    },

    dispose() {
      engine = null;
      shutdown();
    },
  };
}
