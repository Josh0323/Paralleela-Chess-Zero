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

// Yields and checks the abort flag before each step; a step in flight always completes
export function treeSearch(create: (root: ChessState, params: SearchParams, evaluator: Evaluator) => Promise<SearchTree>): Search {
  return async (start, params, evaluator, options = {}) => {
    if (!Number.isSafeInteger(params.nodes) || params.nodes < 1) throw new Error(`nodes must be a safe integer ≥ 1, received ${String(params.nodes)}`);
    const root = ChessState.fromSnapshot(start);
    if (root.status().kind !== 'ongoing') throw new Error(`Cannot search a finished game (${root.fen()})`);
    const legal = root.legalMoveIds();
    if (legal.length === 1) {
      return { move: legal[0]!, rootWdl: null, nodes: 0, children: [{ move: legal[0]!, visits: 0, q: params.unvisitedValue, prior: 1 }], stopReason: 'only-move' };
    }
    const tree = await create(root, params, evaluator);
    try {
      while (!tree.done) {
        await options.yieldNow?.();
        if (options.signal?.aborted) break;
        await tree.step();
      }
      const summary = await tree.root();
      const children: RootChild[] = summary.children
        .map((c) => ({ move: c.move, visits: c.visits, q: c.q ?? params.unvisitedValue, prior: c.prior }))
        .sort((a, b) => b.visits - a.visits || b.prior - a.prior || compareMoveIds(a.move, b.move));
      const stopReason: SearchResult['stopReason'] = tree.done ? 'budget' : 'aborted';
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
