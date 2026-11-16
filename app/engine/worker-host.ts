import { absoluteModelUrl, type EngineChoice } from '../models';
import type { EngineHost, HostMessage, WorkerRequest } from './host';

export function createWorkerHost(onMessage: (message: HostMessage) => void, stopTimeoutMs = 1000): EngineHost {
  let worker: Worker | null = null;
  let engine: EngineChoice | null = null;
  let disposed = false;
  let killTimer: ReturnType<typeof setTimeout> | undefined;
  const inFlight = new Set<number>();
  const stopping = new Set<number>();

  // Always async, so the game never handles a host message in the middle of its own dispatch
  const emit = (message: HostMessage): void => queueMicrotask(() => !disposed && onMessage(message));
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

    search(requestId, start, params, mode) {
      if (!worker) {
        emit({ type: 'error', requestId, message: 'Engine is not running' });
        return;
      }
      inFlight.add(requestId);
      post(mode === undefined ? { type: 'search', requestId, start, params } : { type: 'search', requestId, start, params, mode });
    },

    stop(requestId) {
      if (!inFlight.has(requestId)) return;
      stopping.add(requestId);
      post({ type: 'stop', requestId });
      killTimer ??= setTimeout(() => {
        emit({ type: 'log', message: `Engine did not stop within ${stopTimeoutMs} ms; restarting it` });
        restart();
      }, stopTimeoutMs);
    },

    dispose() {
      disposed = true;
      shutdown();
    },
  };
}
