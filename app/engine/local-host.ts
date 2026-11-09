import { UniformEvaluator, type Evaluator, type Search } from '../../src/index.js';
import { errorMessage, type EngineHost, type HostMessage } from './host';
import { searchForStub } from './stubs';

// Runs the engine on the main thread; replaced by the worker host in step 7
export function createLocalHost(onMessage: (message: HostMessage) => void): EngineHost {
  let search: Search | null = null;
  let evaluator: Evaluator | null = null;
  let current: { id: number; flag: { aborted: boolean } } | null = null;
  let disposed = false;
  const send = (message: HostMessage) => setTimeout(() => !disposed && onMessage(message), 0);

  return {
    init(engine) {
      send({ type: 'loading' });
      if (engine.kind === 'model') {
        send({ type: 'error', message: 'Model engines are not supported yet' });
        return;
      }
      search = searchForStub(engine.stub);
      evaluator = new UniformEvaluator();
      send({ type: 'ready' });
    },

    search(requestId, start, params) {
      const flag = { aborted: false };
      current = { id: requestId, flag };
      setTimeout(async () => {
        if (!search || !evaluator) return;
        const begin = performance.now();
        try {
          const result = await search(start, params, evaluator, { signal: flag });
          if (!flag.aborted) send({ type: 'result', requestId, report: { ...result, timeMs: performance.now() - begin } });
        } catch (error) {
          send({ type: 'error', requestId, message: errorMessage(error) });
        }
      }, 0);
    },

    stop(requestId) {
      if (current?.id === requestId) current.flag.aborted = true;
    },

    dispose() {
      disposed = true;
      if (current) current.flag.aborted = true;
    },
  };
}
