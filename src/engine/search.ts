import { compareMoveIds, type MoveId } from '../chess/move.js';
import { ChessState } from '../chess/state.js';
import type { Evaluator, RootChild, Search, SearchParams, SearchResult, Wdl } from './contract.js';

// A search tree that owns its budget; treeSearch drives it and builds the report
export interface SearchTree {
  /** Simulations run so far */
  readonly nodes: number;
  /** The budget is spent */
  readonly done: boolean;
  step(): Promise<void>;
  root(): RootSummary | Promise<RootSummary>;
  dispose?(): void;
}

export interface RootSummary {
  /** Defaults to the first child in report order */
  readonly move?: MoveId;
  readonly wdl: Wdl | null;
  /** In any order; q is null for an unvisited move */
  readonly children: readonly { readonly move: MoveId; readonly visits: number; readonly q: number | null; readonly prior: number }[];
}

// How often onProgress may be called, regardless of how often a step completes
const PROGRESS_INTERVAL_MS = 100;

function reportChildren(summary: RootSummary, unvisitedValue: number): RootChild[] {
  return summary.children
    .map((c) => ({ move: c.move, visits: c.visits, q: c.q ?? unvisitedValue, prior: c.prior }))
    .sort((a, b) => b.visits - a.visits || b.prior - a.prior || compareMoveIds(a.move, b.move));
}

// Yields and checks the abort flag and time limit before each step; a step in flight always completes
export function treeSearch(create: (root: ChessState, params: SearchParams, evaluator: Evaluator) => Promise<SearchTree>): Search {
  return async (start, params, evaluator, options = {}) => {
    if (!Number.isSafeInteger(params.nodes) || params.nodes < 1) throw new Error(`nodes must be a safe integer ≥ 1, received ${String(params.nodes)}`);
    if (params.timeLimitMs !== undefined && !(params.timeLimitMs > 0)) throw new Error(`timeLimitMs must be > 0, received ${String(params.timeLimitMs)}`);
    const root = ChessState.fromSnapshot(start);
    if (root.status().kind !== 'ongoing') throw new Error(`Cannot search a finished game (${root.fen()})`);
    const legal = root.legalMoveIds();
    if (legal.length === 1) {
      return { move: legal[0]!, rootWdl: null, nodes: 0, children: [{ move: legal[0]!, visits: 0, q: params.unvisitedValue, prior: 1 }], stopReason: 'only-move' };
    }
    const tree = await create(root, params, evaluator);
    try {
      const deadline = params.timeLimitMs !== undefined ? Date.now() + params.timeLimitMs : null;
      let timedOut = false;
      let lastProgress = Date.now();
      while (!tree.done) {
        await options.yieldNow?.();
        if (options.signal?.aborted) break;
        if (deadline !== null && Date.now() >= deadline) {
          timedOut = true;
          break;
        }
        await tree.step();
        if (options.onProgress) {
          const now = Date.now();
          if (now - lastProgress >= PROGRESS_INTERVAL_MS) {
            lastProgress = now;
            const summary = await tree.root();
            const children = reportChildren(summary, params.unvisitedValue);
            options.onProgress({ move: summary.move ?? children[0]!.move, rootWdl: summary.wdl, nodes: tree.nodes, children });
          }
        }
      }
      const summary = await tree.root();
      const children = reportChildren(summary, params.unvisitedValue);
      const stopReason: SearchResult['stopReason'] = timedOut ? 'time' : tree.done ? 'budget' : 'aborted';
      return { move: summary.move ?? children[0]!.move, rootWdl: summary.wdl, nodes: tree.nodes, children, stopReason };
    } finally {
      tree.dispose?.();
    }
  };
}

// One network evaluation of the root and no tree: plays the highest prior and reports the raw policy
export const policySearch: Search = treeSearch(async (root, _params, evaluator) => {
  const [evaluation] = await evaluator.evaluate([root]);
  const children = [...evaluation!.priors].map(([move, prior]) => ({ move, visits: 0, q: null, prior }));
  return { nodes: 0, done: true, step: async () => {}, root: () => ({ wdl: evaluation!.wdl, children }) };
});
