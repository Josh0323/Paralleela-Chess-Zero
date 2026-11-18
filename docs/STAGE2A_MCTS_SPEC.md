# Stage 2A: Chess-Aware Serial MCTS — Specification and Implementation Plan

Status: **specification only**. Nothing in this document is implemented. Stage 2B implements it after independent review.

Review status: the architecture review conditionally approved D1, D3, D6, D9, D12, the internal Stage 1 helper imports, U1–U5 and U7–U8. This revision applies that review's corrections (§18.2) and awaits re-review.

Baseline: branch `feat/serial-mcts-stage2` at `c7d6659`, which is `origin/main` after the merge of the browser UI and the engine contract (PR #1).
- This document was first written against Stage 1 commit `3a402d5`. It was revised on 2026-11-09 after the integration audit in §1.4.
- `git diff 3a402d5 c7d6659 -- src/chess src/search test/chess test/search` is empty, so every Stage 0 and Stage 1 fact in §1 still holds.
- 314 tests pass at `c7d6659` (`npx vitest run`, 16 files):
  - 268 are Stage 0 and Stage 1 tests, unchanged since `3a402d5`
  - 9 are in `test/engine/stubs.test.ts`
  - 37 are UI tests in `app/` (controller, report, setup, model cache)

This document uses the source keys of `docs/PAPER_TRACEABILITY.md` (AZ17, AGZ, PMCTS, AZG, CJS, FIDE). Every row and decision is labeled:

| Label | Meaning |
|---|---|
| **Paper** | Stated in a cited paper, quoted below |
| **Reference code** | Taken from AZG `MCTS.py` |
| **Library** | chess.js 1.4.0 behavior, inherited through the Stage 0 adapter |
| **Contract** | Required by `src/engine/contract.ts` or by the UI code that consumes it (merged in PR #1). It is not a paper requirement and not our free choice |
| **Project** | Our own decision; no cited source or existing contract prescribes it |

## 1. Interfaces this design builds on (inspected, not assumed)

All signatures below were read from the source at `c7d6659`.

### 1.1 Stage 0, `src/chess/`

| Interface | Behavior relied on |
|---|---|
| `ChessState` | Immutable and frozen. It is the pair (`startFen`, `history()`), and the position is derived by replaying the history on a private chess.js instance |
| `ChessState.play(move)` | Returns a new state, and the parent is unchanged. It replays the full history, so it costs O(ply) |
| `ChessState.legalMoveIds()` | Frozen `MoveId[]` sorted by `compareMoveIds`, deterministic, and nonempty for every `ongoing` position (the adapter asserts this) |
| `ChessState.status()` | `GameStatus`: `ongoing`, `checkmate` with `winner`, or `draw` with `reasons`. Cached, and checkmate takes precedence |
| `ChessState.sideToMove`, `ply`, `history()`, `snapshot()`, `fen()` | `fen()` is lossy with respect to repetition history |
| `ChessState.fromSnapshot` / `fromFen` | Only `fromSnapshot` preserves pre-root history. `fromSnapshot` checks every move for legality during replay and throws `ChessAdapterError('invalid-snapshot')` otherwise |
| `ChessStateSnapshot` | `{ startFen: string; moves: readonly string[] }`, plain data that survives `postMessage` structured cloning |
| `DRAW_REASON_FIDE` | Maps each draw reason to its FIDE article and claim or automatic status |
| `MoveId`, `compareMoveIds` | Branded UCI string and its code-unit order |

### 1.2 Stage 1, `src/search/`

| Function | Exported from `src/search/index.ts` | Used by Stage 2 for |
|---|---|---|
| `selectPuctAction(edges, options)` | yes | Every in-tree selection, including scoring, validation and the tie-break |
| `backupPath(path, leaf)` | yes | Every backup, including signs, alternation checks and N + 1 |
| `terminalValue(status, sideToMove)` | yes | Exact values of terminal nodes |
| `initialEdgeStats(prior)` | yes | Edge creation at expansion |
| `validatePriorDistribution(priors)` | yes | Checking evaluator priors, never rescaling them |
| `PRIOR_SUM_TOLERANCE` | yes | Also used as the WDL sum tolerance (§8.2) |
| `meanActionValue(stats)` | yes | Reporting Q for visited edges |
| `parentVisitCount(edges)` | yes | Not used. Selection computes n inside `selectPuctAction`, and the invariant checker sums visits itself (§10.1) |
| `valueForPlayer(value, player)` | yes | Not used. `backupPath` performs every perspective conversion in traversal, and the invariant checker recomputes signs itself (§10.1) |
| `assertUnitValue` (`errors.ts`), `assertEdgeStats` (`edge.ts`), `assertExplorationSchedule` (`exploration.ts`) | **no**; module-internal exports | Validating evaluator values and options, imported by relative path inside the package |

`PuctOptions` is `{ exploration: ExplorationSchedule; unvisitedValue: number }`. Both fields also appear, with the same types, in the contract's `PuctParams` (§1.3).

Facts about these functions that the design depends on:

- `selectPuctAction` uses n = Σ_b N(s,b) and never n + 1.
- When n = 0, `selectPuctAction` evaluates U = 0 for every edge, so the tie-break picks the largest prior and then the smallest `MoveId`.
- `selectPuctAction` validates every edge, the prior vector and the options on each call.
- `backupPath` rejects an empty path with `empty-path`, requires the players to alternate, and returns new frozen statistics without mutating its input.

### 1.3 Engine contract and its UI consumers (merged in PR #1)

`src/engine/contract.ts` is re-exported by `src/index.ts` through `export * from './engine/index.js'`.

| Interface | Definition at `c7d6659` | Consumer that depends on it |
|---|---|---|
| `Search` | `(start: ChessStateSnapshot, params: SearchParams, evaluator: Evaluator, options?: SearchOptions) => Promise<SearchResult>` | `app/engine/worker.ts` `runSearch` |
| `Evaluator` | `evaluate(states: readonly ChessState[]): Promise<readonly Evaluation[]>` and `dispose(): Promise<void>`. **Asynchronous and batched** | Built once per engine in `worker.ts` `init`; disposed there, never by the search |
| `Evaluation` | `{ priors: ReadonlyMap<MoveId, number>; wdl: Wdl }`. Priors cover "Legal moves only, summing to 1". There is **no scalar value** | — |
| `Wdl` | `{ w, d, l }`, from the perspective of the side to move (file header, line 2) | `app/report.ts` `wdlForWhite(wdl, root.sideToMove)` |
| `PuctParams` (= `SearchParams`) | `algorithm: 'puct'`, `backend: 'cpu'`, `nodes`, `exploration`, `unvisitedValue`, `moveTemperature` ("0 plays the most-visited move"), `seed` | `app/game.ts` `searchParams`: `nodes` from settings (1 to 800), `PMCTS_V4_TABLE1_PUCT`, `unvisitedValue: 0`, `moveTemperature: 0`, `seed: hash32(gameSeed + ply)` |
| `SearchResult` | `move`, `rootWdl: Wdl \| null`, `nodes`, `children: RootChild[]` "Sorted by visits, most first", `stopReason: 'budget' \| 'aborted' \| 'only-move'` | `controller.ts` (the move), `report.ts` `topMoves` (visit shares, Q, prior), `game.ts` `engineInfo` (nodes/s, W/D/L bar) |
| `RootChild` | `{ move, visits, q: number, prior }`. `q` is **not nullable** | `game.ts` renders `signed(move.q)` for the top three moves by visits |
| `SearchOptions` | `signal?: AbortFlag` (`{ aborted: boolean }`), `onProgress?`, `yieldNow?` ("Call often, e.g. once per simulation; the host … uses it to process stop messages") | `worker.ts` passes `signal` and `yieldNow`, **not** `onProgress` |
| `createRng(seed)` | Counter-based PRNG; the README forbids `Math.random` in the search | Not needed in Stage 2B (§12) |
| `UniformEvaluator` | Uniform priors over the legal moves and `wdl = { w: 0.5, d: 0, l: 0.5 }` | The evaluator for every stub engine, and today's `createEvaluator` for models |

UI integration points:

| Location | Content at `c7d6659` |
|---|---|
| `app/engine/registry.ts:5` | `export const modelSearch: Search = createRandomMover();` with `TODO(Ethan): replace with the CPU PUCT search … check options.signal.aborted and call options.yieldNow() once per simulation` |
| `app/engine/registry.ts:9` | `createEvaluator` returns `new UniformEvaluator()`, with `TODO(Gordon)` for the ONNX evaluator |
| `app/engine/stubs.ts` | Every stub engine (`random`, `slow`, `stubborn`, `crash`) is a `createRandomMover` variant |
| `app/public/models.json` | `{ "models": [] }`. No model engine is selectable yet, so `modelSearch` cannot be reached from the UI today |
| `app/game.ts:92` | `TODO(Ethan): confirm these PUCT defaults (exploration schedule, unvisited Q, move temperature)` |

### 1.4 Integration compatibility audit (2026-11-09)

The question: can the Stage 2 search replace `createRandomMover` as a drop-in `Search`, with no change to the UI's code?

The answer has two parts, which this document keeps separate:
- **Contract compatibility: yes, if Stage 2B adopts the revisions in this document.** `createSerialPuctSearch()` has the contract's `Search` type and obeys every contract rule; F9–F13 test this in Node. The original (Stage 1-based) design could not, for the reasons marked ✗.
- **Engine activation: no, not without a UI-owned change.** Nothing in `app/` calls the new search until `app/engine/registry.ts` or the engine list is changed, and `app/public/models.json` currently offers no selectable model. Stage 2B does not make that change (§9.6).

| Area | Original design (`3a402d5`) | Contract and UI at `c7d6659` | Verdict and resolution |
|---|---|---|---|
| State representation | The root is a `ChessState` | `Search` receives a `ChessStateSnapshot`; `game.ts` sends `position.snapshot()` | ✓ Adapter calls `ChessState.fromSnapshot(start)` (§9.2) |
| History preservation | Pre-root history required (§5.2); `fromFen` loses it | The snapshot carries `startFen` plus every game move; `fromSnapshot` replays them | ✓ Repetitions from the game count. For games started from a setup FEN, history before that FEN is unknowable (README limitation) |
| Legal-move ownership | Edges come from `legalMoveIds()`; the evaluator must cover exactly that set | Contract says priors are over "Legal moves only, summing to 1"; `UniformEvaluator` keys its map by `legalMoveIds()`; `controller.ts` re-checks the returned move with `findLegalMove` and reports an illegal move as an engine error | ✓ The rules layer owns legality; the search enforces exact support; the UI checks again |
| Evaluator shape | Synchronous `evaluate(state): { priors, value }` | Asynchronous, batched `evaluate(states[]): Promise<Evaluation[]>`, plus `dispose()` | ✗ → The search consumes the contract `Evaluator` directly (D9, §8). The core becomes asynchronous (D14) |
| Evaluator value | Scalar `value` in [−1, 1] | `wdl` triple only | ✗ → v = w − l, a derived quantity (D8, §8.2) |
| Value perspective | Side to move at the evaluated state | Same, stated in the contract header and README | ✓ Identical convention. `RootChild.q` and `rootWdl` are from the root mover's perspective (§9.3) |
| Name collision | `src/mcts/index.ts` exported `Evaluator`, `LeafEvaluation`, `uniformEvaluator` | `src/index.ts` already has `export *` of the engine's `Evaluator` | ✗ → Two `export *` declarations of `Evaluator` are a TypeScript error (TS2308). `src/mcts/` defines no evaluator type and reuses the contract's (§14) |
| Synchronous vs asynchronous | Public API synchronous; split kept private | `Search` returns a `Promise`; the evaluator is awaited | ✗ → Async `create` and `runSimulation`. The read-only descent and the throw-free commit stay synchronous (§6.2) |
| Cancellation | None | `signal.aborted` must be polled, `yieldNow()` awaited once per simulation. As a recovery policy, `worker-host.ts` restarts a worker that has not answered a stop within `stopTimeoutMs` (default 1000 ms) | ✗ → Polled at simulation boundaries (D16, §9.4). The timeout is the host's fallback, not a bound the search guarantees |
| Worker communication | Not considered | Only `SearchResult` crosses `postMessage`. It must be plain data. The `Search` must be reusable across requests, because `worker.ts` holds one per engine | ✓ The adapter builds a fresh tree per call and returns plain, frozen data |
| Analysis reporting | `rootStatistics()` reports `q: null` for unvisited edges | `RootChild.q` is `number`; `children` sorted by visits; `rootWdl` used for the W/D/L bar | ✗ → The adapter maps the null Q to a number (U2). The core keeps `null` (D11) |
| Budget semantics | `runSimulations(k)`; root evaluated outside the budget (D6) | `params.nodes` (1 to 800 from settings); `SearchResult.nodes` feeds nodes/s | ✓ `nodes` means completed simulations, which equals Σ N(root,·) (D6, §9.3) |
| Move temperature and seed | Temperature deferred to Stage 2C | `moveTemperature` and `seed` are always present; the UI sends `moveTemperature: 0` | ✓ for τ = 0. Any other temperature is rejected with `unsupported-params` (D18). The seed is accepted and unused |
| Terminal root | Throws `terminal-root` | `controller.ts` never requests a search in a terminal position (`advance` ends the game on any non-ongoing `status()`); `createRandomMover` throws when no legal move exists | ✓ Same behavior. Unlike the stub, a threefold or fifty-move root also throws, which the UI cannot trigger |
| Deterministic testing | Synchronous scripted evaluators | Contract evaluator is async | ✓ Async evaluators that resolve deterministically keep every fixture exact. Timing never affects the tree (§6.2) |
| Error propagation | `MctsError` with `code` and `cause` | `worker.ts` posts only `error.message`; `code` and `cause` are lost at the worker boundary | ✓, with the rule that every `MctsError` message is self-contained (§11) |
| Engine activation | Not considered | `modelSearch` in `registry.ts` is still `createRandomMover()`; every stub engine is a random mover; `models.json` lists no models | ⚠ Contract-compatible but not active. Activation needs a UI-owned change, deferred until the UI owner agrees (§9.6, U6) |

## 2. Verified source statements used by this stage

These were re-read on 2026-11-09 from the same artifacts listed in `PAPER_TRACEABILITY.md`. The AGZ preprint was re-extracted with `pdftotext`. AZ17 v1 HTML and AZG `MCTS.py` were re-fetched; AZG `master` is still at `f1a78e0505c614205f8c60eaa82cd644a07a84b3`, which re-checks the hash Stage 1 left unverified.

| Id | Source and location | Exact text, or the precise observation |
|---|---|---|
| Q1 | AGZ p. 25, Search Algorithm | "Each node s in the search tree contains edges (s, a) for all legal actions a ∈ A(s)." |
| Q2 | AGZ p. 26, Select | "The first in-tree phase of each simulation begins at the root node of the search tree, s0, and finishes when the simulation reaches a leaf node sL at time-step L. At each of these time-steps, t < L, an action is selected…" |
| Q3 | AGZ p. 26, Expand and evaluate | "The leaf node is expanded and each edge (sL, a) is initialised to {N(sL,a) = 0, W(sL,a) = 0, Q(sL,a) = 0, P(sL,a) = pa}; the value v is then backed up." |
| Q4 | AGZ p. 26, Backup | "The edge statistics are updated in a backward pass through each step t ≤ L." |
| Q5 | AGZ p. 27 | "…leaf nodes are always expanded, rather than using dynamic expansion…" |
| Q6 | AGZ p. 27 | "A transposition table was also used in the large (40 block, 40 day) instance of AlphaGo Zero." No further detail is given. |
| Q7 | AGZ pp. 26–27, Play | The tree is reused: "the child node corresponding to the played action becomes the new root node". This is **deferred** (§12). |
| Q8 | AZ17 Methods › Domain Knowledge, item 2 | The rules "are used during MCTS, to simulate the positions resulting from a sequence of moves, to determine game termination, and to score any simulations that reach a terminal state." |
| Q9 | AZ17 Methods › Representation | "the repetition count for that position (3 repetitions is an automatic draw in chess; 4 in shogi); and the number of moves without progress in chess (50 moves without progress is an automatic draw)" |
| Q10 | AZ17 Methods › Domain Knowledge, item 5 | "Chess and shogi games exceeding a maximum number of steps (determined by typical game length) were terminated and assigned a drawn outcome". This is a self-play game cap, **not** a search rule, and is out of scope. |
| Q11 | AZ17 Methods › Configuration | "During evaluation, AlphaZero selects moves greedily with respect to the root visit count." |
| Q12 | AZ17 Table S1 | Chess input planes include "Repetitions 2" and "No-progress count 1", and "The first set of features are repeated for each position in a T=8-step history". The evaluator therefore needs history, not just a FEN. |
| Q13 | AZG `MCTS.py` lines 75, 77–81 | Every table is keyed by `s = self.game.stringRepresentation(canonicalBoard)`. A terminal result is cached in `Es[s]` and returned as `-Es[s]` with no network call. |
| Q14 | AZG lines 83–102 | A state seen for the first time is evaluated and expanded, and the function returns `-v` **without** updating any edge of that state. `Ns[s] = 0` is set at line 101. |
| Q15 | AZG lines 37–38 | `getActionProb` calls `search` exactly `numMCTSSims` times. On a fresh root, the first call is consumed by expanding the root (Q14), so Σ_a Nsa(root, a) = numMCTSSims − 1. |
| Q16 | AZG lines 43–45 | With `temp == 0` it chooses uniformly at random among the actions of maximal count. |

No cited paper defines a win/draw/loss output: AZ17 and AGZ use a scalar value head v ≈ E[z] with z ∈ {−1, 0, +1}. The WDL triple is a **Contract** choice. LC0 (inspected at `bf15d55`) stores W − L and D and scores Q = (W − L) + draw_score·D (`node.h` line 168); with its default draw score of 0 that is the scalar §8.2 derives.

## 3. Summary of decisions

| # | Decision | Choice | Origin |
|---|---|---|---|
| D1 | Graph shape | **Tree**: every node has exactly one parent edge, and there is no transposition table | Paper (Q1, "search tree"); rejecting AZG's state-keyed tables (Q13) is Project |
| D2 | Node identity | The path of `MoveId`s from the root, equivalently the node's `ChessState` history. Never the FEN | Project, needed for exact repetition |
| D3 | Terminal predicate | Exactly `ChessState.status().kind !== 'ongoing'`: checkmate, stalemate, insufficient material, threefold repetition and the fifty-move rule are all terminal | Paper (Q8, Q9: AZ17 calls threefold and fifty-move "automatic" draws) + Library; this deviates from FIDE's claim rule (Arts. 9.2, 9.3). **Resolves P17**, conditionally approved (§18.1). Consistent with the UI, whose `advance` already ends the game on these statuses |
| D4 | Terminal value | `terminalValue(status, sideToMove)` (Stage 1 S19): −1 for the mated side to move, and +0 for every draw | Paper (AZ17 z ∈ {−1, 0, +1}) |
| D5 | Expansion | Leaf nodes are expanded on their first visit: evaluated once, with an edge created for every legal move, including zero-prior moves | Paper (Q1, Q3, Q5) |
| D6 | Root initialization | The root is evaluated and expanded when the search is created, **outside** the simulation count. After k simulations, Σ_b N(root,b) = k exactly, and `SearchResult.nodes` = k | Project; differs from AZG, where the first simulation is consumed by the root (Q15) |
| D7 | Terminal root | `SerialMcts.create` over a terminal root succeeds and reports its exact value; simulations and move choice throw `terminal-root`. The `Search` adapter rejects with `terminal-root` before any evaluator call | Project; matches `createRandomMover`, which also throws when it cannot move |
| D8 | Value perspective | Values describe the player to move at the state; edge W is from the parent's mover's perspective; all signs come from `backupPath`. The evaluator value is v = w − l of the contract WDL, for `state.sideToMove` | Paper (AGZ p. 6, perspective) + Reference code (AZG lines 67–69; LC0 `node.h` lines 284–286), as in Stage 1 S16; the WDL perspective is Contract; v = w − l follows AZ17's v ≈ E[z\|s] and matches LC0 `GetQ` with its default draw score 0 (§8.2) |
| D9 | Evaluator contract | The contract's asynchronous, batched `Evaluator`, called with exactly one state per call; the full `ChessState` is passed; priors must cover **exactly** the legal moves; WDL validated; nothing is rescaled; never called on a terminal state | Interface is Contract; terminal states scored by the rules is Paper (Q8); exact-support, no-rescale and batch-size-1 are Project |
| D10 | Atomic simulation | A simulation that throws or rejects leaves the tree exactly as it was. Every value the commit needs, including the frozen `SimulationTrace`, is built before the commit starts. The commit itself consists only of assignments that cannot throw | Project |
| D11 | Zero-visit edges | In selection, Q = `unvisitedValue` (Stage 1). In the core's reports, Q = `null`, never a number. The `Search` adapter maps it to a number only at the contract boundary (U2) | Paper (Q = 0 at expansion, Q3) for selection; reporting is Project; the adapter mapping is forced by Contract |
| D12 | Final move | Greedy by root visit count; ties go to the larger prior, then the smaller `MoveId` | Paper (Q11) for greedy choice; the deterministic tie-break is Project, where AZG chooses randomly (Q16). Contract: `moveTemperature: 0` "plays the most-visited move" |
| D13 | No new mathematics | `src/mcts/` contains no PUCT, logarithm, square-root, sign or N + 1 arithmetic. All of it is delegated to Stage 1. The one new formula, v = w − l, lives in a single named function | Project |
| D14 | Asynchronous core | `SerialMcts.create` and `runSimulation` return promises. Only the evaluator call is awaited. The descent before it and the commit after it are synchronous | Contract (async evaluator); the split is Project |
| D15 | Integration adapter | `createSerialPuctSearch(): Search` is the drop-in replacement for `createRandomMover`. It builds a fresh tree per call and maps the core's reports onto `SearchResult` | Contract |
| D16 | Cancellation | Before each simulation the adapter awaits `yieldNow()` and then checks `signal.aborted`. An in-flight simulation always completes and commits. An aborted search still resolves with a legal move. On a root with two or more legal moves, if the abort comes before the first simulation, that move is the highest-prior root move, with `stopReason: 'aborted'` and `nodes: 0`, and no simulation runs | Contract (README and `registry.ts` TODO); boundary-only polling and the zero-simulation result are Project (U1) |
| D19 | Progress callback | `onProgress` runs only after a simulation has committed. A throwing callback rejects the search with that same error. No further simulation, evaluator call or `yieldNow` follows, and nothing already committed is rolled back | Project (U5) |
| D17 | Root-evaluation diagnostics | `SearchResult.rootWdl` is the evaluator's WDL at the root, not a search-derived value | Project (U3) |
| D18 | Unsupported parameters | `moveTemperature ≠ 0`, or `algorithm`/`backend` other than `'puct'`/`'cpu'`, reject with `unsupported-params` before any evaluator call. `seed` is accepted and unused | Project; temperature is Stage 2C (§12) |

## 4. Ownership and lifetime

### 4.1 Objects

```text
createSerialPuctSearch()            stateless Search function; one per engine in worker.ts
 └─ per call: SerialMcts            built, run and dropped inside a single Search call

SerialMcts (core facade, one per search)
 ├─ options: MctsOptions               frozen copy, validated at creation
 ├─ evaluator: Evaluator               contract type; borrowed, never mutated, never disposed
 ├─ simulations: number                completed simulations
 ├─ pending: boolean                   true from the start of runSimulation until it settles
 └─ root: SearchNode                   exclusively owned
       SearchNode = ExpandedNode | TerminalNode
       ExpandedNode
        ├─ state: ChessState           immutable, owned by this node only
        ├─ wdl: Wdl                    frozen copy of the evaluator's WDL
        ├─ value: PerspectiveValue     w − l, player = state.sideToMove
        └─ edges: TreeEdge[]           one per legal move, in legalMoveIds() order, fixed length
              TreeEdge
               ├─ action: MoveId       immutable
               ├─ stats: EdgeStats     frozen Stage 1 value; the slot is reassigned only at commit
               └─ child: SearchNode | null
       TerminalNode
        ├─ state: ChessState
        └─ terminal: PerspectiveValue  terminalValue(status, sideToMove), computed once
```

### 4.2 Rules

1. **A node exists only if it is expanded or terminal.** No node is ever "created but unexpanded". The child of an edge is created, evaluated or classified, and attached in the same simulation, at commit time. Hence `edge.child === null` exactly when `edge.stats.visits === 0` (invariant I2).
2. **Single ownership.** Each node is referenced by exactly one parent edge, or by the facade if it is the root. There are no parent pointers. Backup uses the path recorded during descent, so the structure is acyclic by construction, and a subtree can later be detached by keeping one child reference (needed for tree reuse, §12).
3. **Chess states are never shared between nodes.** A node's state is `parent.state.play(action)`, created exactly once. `ChessState` is immutable, so sharing would be safe anyway, but one state per node keeps the history equal to the path (D2).
4. **Statistics are immutable values in mutable slots.** `TreeEdge.stats` always holds a frozen `EdgeStats` returned by a Stage 1 function. The tree never edits `visits` or `totalValue` fields. It only replaces the slot with `backupPath`'s output.
   - `TreeEdge` objects and the facade are internal and never frozen, have no setters, and are not proxies.
   - Assigning to `stats`, `child` and `simulations` therefore cannot throw. The nonthrowing commit (§6.2) depends on this.
5. **Nothing internal escapes.** The public API returns new deep-frozen plain-data views (`rootStatistics`, `describe`, the adapter's `SearchResult`). Callers can never obtain a `SearchNode` or `TreeEdge`. Everything that reaches `postMessage` is plain data.
6. **Lifetime.** A tree lives only for one `Search` call. There is no explicit disposal and no state kept between calls, so the single `Search` instance that `worker.ts` holds per engine is safe to reuse. Each node holds one chess.js instance plus an O(ply) history, so memory is O(nodes × ply), at most 801 nodes for the UI's 800-node maximum. This is acceptable for the CPU baseline and is noted as a cost.
7. **The evaluator is borrowed.** The search calls only `evaluate([state])`. It never calls `dispose()`; `worker.ts` owns that. The evaluator receives a frozen `ChessState` and cannot reach the tree unless the caller wires it to the search. Any such reentry is rejected (`reentrant-call`).
8. **One simulation at a time.** While `pending` is true, `runSimulation` and `runSimulations` reject with `reentrant-call`. This covers both reentry from inside `evaluate` and a second concurrent call. The read-only members (`rootStatistics`, `describe` and so on) stay available and see the tree as it was before the pending simulation, because nothing is mutated until commit.

## 5. History-aware identity, repetition and draw rules

### 5.1 Identity

- A node is identified by its position in the tree, which equals `(root.startFen, root.history() ++ path)`. That is exactly the `ChessState`'s identity.
- Two nodes with the same FEN are **different nodes** whenever their paths differ (transpositions). They are evaluated separately and keep separate statistics.
- `fen()` may be shown in diagnostics but is never used as a key.

**Why not a transposition table (D1).** AZG keys every table by the board string (Q13). In chess, two histories that reach the same placement can have different repetition counts, so one can be a threefold draw while the other is ongoing (fixture F3). Merging them by board would give one of them the wrong terminal status and value. A history-keyed table would never merge anything that a tree keeps apart, so it adds nothing. AGZ's 40-block transposition table (Q6) is not specified, so it cannot be reproduced. A DAG with per-history terminal checks is a possible later optimization, but not a Stage 2 requirement.

### 5.2 Repetition

- **Pre-root history counts.** The adapter builds the root with `ChessState.fromSnapshot(start)`. The UI sends `position.snapshot()`, which carries the game's `startFen` and every move played, so repetitions from the actual game are included.
- A root built with `ChessState.fromFen` has no pre-root history, and the search cannot recover it. The `SerialMcts.create` TSDoc must say that callers who know the game history pass `ChessState.fromSnapshot(...)`. Fixture F3 shows the difference.
- For a game the UI started from a setup FEN, positions before that FEN are unknown to everyone, which is the README's "FEN loses earlier history" limitation. The search cannot fix this.
- **In-tree repetitions** are counted because each child state is `parent.state.play(action)`, which extends the same history.
- **Threshold:** a position becomes terminal the third time it occurs (chess.js `_positionCount ≥ 3`; AZ17 Q9; Stage 0 R11).
- **Inherited limitation (Stage 0 R13):** chess.js can under-count repetitions after a double pawn push with a capture that is pseudo-legal but not legal. This can only delay a draw, never invent one. Stage 2 does not change this.
- No twofold-repetition shortcut is used. Engines sometimes score the first in-tree repetition as a draw, but no cited source does, and it would change values relative to D3.

### 5.3 Fifty-move rule

- Terminal when the halfmove clock reaches 100 (chess.js `_halfMoves >= 100`; AZ17 Q9). The clock survives `fromFen`, because it is a FEN field, and replay.
- A checkmate delivered on the 100th half-move is checkmate, not a draw (Stage 0 R8). Fixture F2 depends on this.

### 5.4 Terminal handling

| Situation | Behavior | Evaluator called? |
|---|---|---|
| Child reached for the first time is terminal | `TerminalNode` created with `terminalValue`; that value is backed up | No |
| Terminal child reached again | Its cached `terminal` value is backed up again; `play()` and `status()` are not repeated | No |
| Root is terminal | §7.3 | No |

## 6. One simulation

### 6.1 Perspective and visit-count semantics

| Quantity | Definition | Perspective |
|---|---|---|
| `ExpandedNode.value` | v(s) = w − l of the evaluator's WDL (§8.2) | The player to move at s |
| `TerminalNode.terminal` | `terminalValue(status, sideToMove)` | The player to move at s |
| W(s,a) | Sum of backed-up values through (s,a) | The player to move at s, the **parent** |
| Q(s,a) | W/N for N > 0, from `meanActionValue` | The player to move at s |
| N(s,a) | Number of completed simulations whose path contains (s,a) | — |
| n(s) | Σ_b N(s,b), computed inside Stage 1 `selectPuctAction` for selection | — |
| Simulations completed | Count of committed simulations; reported as `SearchResult.nodes` | — |

Consequences, all checked by the invariant checker in §10:

- **Root:** n(root) = simulations completed. The root's own evaluation is not a simulation (D6).
- **Nonterminal, non-root node s with parent edge e:** N(e) = 1 + n(s). The 1 is the simulation that expanded s, which ends at s and updates no edge of s (Q3, Q14).
- **Terminal node s with parent edge e:** n(s) = 0, there are no edges, and N(e) counts its visits.
- A node visit count, which is how PMCTS v4 (§3.3: M(s_{T+1}) = 1) and mctx (`node_visits`) count, equals N(e), that is n(s) + 1 for expanded non-root nodes. Selection still uses n(s), as AGZ p. 26 and MZ Eq. (2) do (Deviation 3 in `PAPER_TRACEABILITY.md`). Stage 2 does **not** reopen that decision. It only makes both quantities observable.

### 6.2 Pseudocode

The simulation has four phases:
1. A synchronous, read-only descent.
2. At most one awaited evaluator call, which only builds a detached leaf.
3. A synchronous preparation step that computes every new value, including the frozen `SimulationTrace`. It may throw, and it writes nothing.
4. A synchronous commit made only of assignments that cannot throw (§4.2 rule 4).

```text
async runSimulation(): SimulationTrace
  if pending: throw MctsError('reentrant-call')      // as a rejected promise
  if root is TerminalNode: throw MctsError('terminal-root')
  pending = true
  try
    // Phase 1: synchronous descent; reads the tree, writes nothing
    path = []                                        // list of (node, edgeIndex)
    node = root
    loop
      // Stage 1 does all scoring, validation and tie-breaking
      selection = selectPuctAction(node.edges.map(e => ({ action: e.action, stats: e.stats })), options.puct)
      edge = node.edges[selection.index]
      path.push({ node, index: selection.index })
      if edge.child === null
        childState = node.state.play(edge.action)
        break to phase 2 with kind = 'new'
      if edge.child is TerminalNode
        newLeaf = null
        leafValue = edge.child.terminal
        kind = 'terminal-revisit'
        break to phase 3
      node = edge.child                              // an ExpandedNode: keep descending
    // Phase 2: build the leaf, but do not attach it yet
    newLeaf = await prepareNode(childState)          // may evaluate; may reject
    leafValue = newLeaf is TerminalNode ? newLeaf.terminal : newLeaf.value
    kind = newLeaf is TerminalNode ? 'terminal-new' : 'expanded'
    // Phase 3: prepare everything; may throw; still writes nothing
    targets = path.map(p => p.node.edges[p.index])   // TreeEdge references, resolved before any write
    // Stage 1 computes every new statistic, including signs and N + 1, and validates alternation
    updated = backupPath(targets.map((e, t) => ({ stats: e.stats, player: path[t].node.state.sideToMove })), leafValue)
    if updated.length !== targets.length: throw MctsError('invariant-violation')
    trace = deepFreeze({
      path: targets.map(e => e.action),
      kind,
      leafValue: { value: leafValue.value, player: leafValue.player },
    })
    leafEdge = newLeaf === null ? null : last(targets)
    // Phase 4: commit
    commit(targets, updated, leafEdge, newLeaf)
    return trace                                     // built in phase 3, before any write
  finally
    pending = false

commit(targets, updated, leafEdge, newLeaf)          // assignments only; no calls, no allocation, no getters
  for t in 0 ..< targets.length: targets[t].stats = updated[t]
  if leafEdge !== null: leafEdge.child = newLeaf
  simulations = simulations + 1                      // a simulation counter, not a visit count; bounded by Σ N(root,·)

async prepareNode(state): SearchNode                 // pure with respect to the tree
  status = state.status()
  if status.kind !== 'ongoing'
    return { kind: 'terminal', state, terminal: terminalValue(status, state.sideToMove) }   // no await on this path
  evaluation = await readEvaluation(state, evaluator)  // §8.2: calls evaluate([state]) once, validates everything
  return {
    kind: 'expanded',
    state,
    wdl: evaluation.wdl,
    value: { value: evaluation.value, player: state.sideToMove },
    edges: state.legalMoveIds().map((action, i) => ({ action, stats: initialEdgeStats(evaluation.priors[i]), child: null })),
  }
```

Notes on the pseudocode:

- **Selection at an expanded node with n = 0.** This happens on the second visit to any non-root node, and on the first simulation at the root. Stage 1 then picks the highest prior and breaks ties by the smallest `MoveId` (Stage 1 S13). Nothing special is coded in Stage 2.
- **Leaf.** A leaf is either a never-traversed edge's child, which is new, or a terminal node. It is never an expanded node, which matches AGZ's "leaf nodes are always expanded" (Q5) and t < L (Q2).
- **Atomicity (D10).** The only operations that can throw or reject are:
  - `selectPuctAction` (malformed statistics; `non-finite-result` with extreme options)
  - `play`, which cannot fail for an action taken from `legalMoveIds()` but is not trusted
  - `status`, `prepareNode`, the evaluator and its validation
  - `backupPath` and the length check of its result
  - building and freezing the trace

  All of them run before `commit`. Because Stage 1 returns new frozen statistics and the new leaf is detached until commit, a thrown error or a rejected promise leaves every slot unchanged.
- **Why `commit` cannot throw.**
  - It only indexes two arrays of equal, already-checked length and assigns to fields of unfrozen internal objects (§4.2 rule 4).
  - It makes no calls and allocates nothing, so the only failure it could suffer is memory exhaustion, which no JavaScript code can guard against.
  - It is the last statement before `return trace`, so nothing that can throw runs after a write.
  - A reviewer checks this structure (§17, criterion 8), because no black-box test can tell trace construction before the commit from after it.
- **The await does not weaken atomicity.** The tree is mutated only by `runSimulation`, and the `pending` guard (§4.2 rule 8) ensures no other mutation can interleave while the evaluation is awaited. The path recorded in phase 1 is therefore still valid in phase 3.
- **Determinism.** No randomness, clock or iteration over unordered collections is used. Edges are in `legalMoveIds()` order, and Stage 1's tie-break does not depend on that order anyway. Two searches with the same root, options and an evaluator whose outputs depend only on its input produce identical trees, however long each evaluation takes to resolve.
- **Batch size 1.** The serial search sends exactly one state per `evaluate` call. Batching several leaves needs virtual loss (P16) and is out of scope (§12).

### 6.3 Budget

`runSimulations(count)` requires a nonnegative safe integer (else `invalid-budget`) and awaits `runSimulation` `count` times in sequence. Each simulation is atomic, but the batch is not. If simulation j rejects, simulations 1..j−1 stay committed and the rejection propagates. This matches the serial semantics and is documented in the TSDoc. The adapter (§9) does not use `runSimulations`, because it must yield and poll between simulations.

## 7. Root behavior

### 7.1 Creation

```text
static async SerialMcts.create(rootState, evaluator, options)
  require rootState instanceof ChessState            // else invalid-options
  require typeof evaluator?.evaluate === 'function'  // else invalid-options
  assertExplorationSchedule(options.puct.exploration)  // Stage 1 internal
  assertUnitValue(options.puct.unvisitedValue)
  root = await prepareNode(rootState)                // the evaluator is called exactly once if the root is nonterminal
  return new SerialMcts(root, evaluator, frozen copy of options)
```

- The root's evaluation is kept as `rootValue()` and `rootWdl()` for diagnostics. It is **not** backed up anywhere, because the root has no parent edge.
- `create` is atomic too: if evaluation fails, the promise rejects and no search object exists.

### 7.2 First simulations

- With n(root) = 0, every U is 0 and every unvisited Q is `unvisitedValue`, so the first simulation takes the largest-prior root move, with ties to the smallest `MoveId`.
- With a uniform prior and constant values, U(unvisited) = C·P·√n is greater than U(visited once) = C·P·√n/2. So the first |A| simulations visit every root move once, in `MoveId` order (fixture F1). This is a consequence of Stage 1's mathematics, not a special rule.

### 7.3 Terminal root (D7)

| Member | Result |
|---|---|
| `create` | Succeeds without calling the evaluator |
| `rootStatus` | The terminal `GameStatus` |
| `rootValue()` | `terminalValue(...)`, for example −1 for a checkmated side to move or 0 for stalemate |
| `rootWdl()` | `null`: the evaluator was not consulted |
| `simulations` | 0 |
| `runSimulation()`, `runSimulations(k)` with k ≥ 1 | Reject with `terminal-root`. `runSimulations(0)` resolves as a no-op |
| `rootStatistics()` | Empty array |
| `greedyAction()`, `visitDistribution()` | Throw `terminal-root` |
| `Search` adapter | Rejects with `terminal-root` before calling the evaluator. The UI never asks (§1.4) |

A silent no-op was rejected because a caller asking for a move in a finished game is a caller bug. Stage 1's `backupPath([])` already throws `empty-path` for the same reason.

### 7.4 Zero-visit actions (D11)

| Where | Treatment |
|---|---|
| Selection | Q = `options.puct.unvisitedValue`, applied by Stage 1. 0 reproduces AGZ (Q3) and AZG line 115 |
| Edges with P = 0 | Still created (Q1: "for all legal actions"). They can be selected once the alternatives' Q falls below `unvisitedValue` (fixture F5, sims 1–5, shows they are not selected while the others stay positive) |
| `rootStatistics()` | `visits: 0`, `totalValue: 0`, `q: null`. Never `unvisitedValue` and never NaN |
| `visitDistribution()` | Exactly 0 for every unvisited action. All legal actions are present as keys |
| `greedyAction()` | Requires simulations ≥ 1, else `no-visits`. Then at least one edge has N ≥ 1, so an unvisited move can never be returned |
| `SearchResult.children[i].q` | A number, because the contract requires one: `params.unvisitedValue` (U2, §18.1) |

`visitDistribution()` is AGZ's π with τ = 1 (P11, restricted to τ = 1). Temperature sampling needs randomness and is deferred (§12).

## 8. Evaluator interface

### 8.1 The contract type is used unchanged

Stage 2 defines **no** evaluator type of its own. It consumes `Evaluator`, `Evaluation` and `Wdl` from `src/engine/contract.ts` (Contract), and `UniformEvaluator` from `src/engine/stubs.ts` is the pure-MCTS baseline and the default test evaluator.

The previous synchronous `Evaluator`, `LeafEvaluation` and `uniformEvaluator` in `src/mcts/evaluator.ts` are **withdrawn**, for three reasons:
- The name `Evaluator` would collide with the contract's in `src/index.ts`.
- A second evaluator interface would need an adapter that the UI never uses.
- The ONNX evaluator (`TODO(Gordon)` in `app/engine/registry.ts`) will implement only the contract type.

**Why this shape still satisfies the original requirements:**
- `evaluate` receives `ChessState` objects, not FENs, so AZ17's T = 8 history and repetition planes (Q12) remain computable.
- The priors map is keyed by `MoveId`, so the evaluator states which move each probability belongs to; nothing depends on positional alignment.
- Masking and renormalizing a network policy remains the evaluator's job; the search never rescales priors.

### 8.2 `readEvaluation(state, evaluator)` (internal, `src/mcts/evaluation.ts`)

| Step | Check | Failure |
|---|---|---|
| 1 | Call `evaluator.evaluate([state])` inside `try`, and await it. A synchronous throw and a rejected promise are treated the same | `evaluator-failed`, with the original error as `cause` |
| 2 | The result is an array of length exactly 1 whose element is an object | `invalid-evaluation` |
| 3 | `priors` is a `Map`, its size equals `legalMoveIds().length`, and every legal move is a key. Missing or extra keys both fail | `invalid-evaluation` |
| 4 | The priors, aligned to `legalMoveIds()` order, pass `validatePriorDistribution` and are never rescaled | Stage 1 `invalid-number`, `invalid-prior` or `invalid-distribution` |
| 5 | `wdl` is an object; `w`, `d` and `l` are finite numbers in [0, 1]; \|w + d + l − 1\| ≤ `PRIOR_SUM_TOLERANCE` (1e-6) | `invalid-evaluation` |
| 6 | v = w − l, then `assertUnitValue(v)` as a defensive check | Stage 1 `invalid-value` (unreachable after step 5) |
| 7 | Return `{ priors: number[], value: v, wdl: frozen copy }` | — |

**Value derivation (Project).** With outcome z ∈ {+1, 0, −1} for win, draw and loss, AZ17's scalar target E[z] equals w·1 + d·0 + l·(−1) = w − l. That makes w − l the scalar the paper's backup expects. The draw mass contributes 0 to the value and is kept only for reporting. The result stays in [−1, 1] even in floating point, because w ≤ 1 and l ≥ 0, and step 6 checks it anyway. `UniformEvaluator` yields v = 0.5 − 0.5 = 0, which matches its documented "value 0".

**WDL tolerance (Project).** Reusing `PRIOR_SUM_TOLERANCE` avoids inventing a second constant. A network's softmax WDL sums to 1 well within 1e-6 in float32.

**Test-only evaluators** in `test/helpers/mcts.ts`. All implement the contract `Evaluator`, resolve deterministically, and have a no-op `dispose`.

| Helper | Behavior |
|---|---|
| `wdlFromValue(v)` | `{ w: (1 + v)/2, d: 0, l: (1 − v)/2 }`. For the dyadic values used in §13 this is exact, and w − l = v exactly |
| `scriptedEvaluator(table, fallback, key)` | Looks up `key(state)` in a table. The default key is `history().join(' ')`, the move path from `startFen`; F3 passes `state.fen()` instead. The table holds `{ priors: Record<string, number>, value }` entries, with an optional `wdl` that overrides `wdlFromValue(value)`. Unlisted keys use `fallback`, which is uniform priors and a fixed value. Listed priors are expanded to every legal move, with 0 for unlisted moves. An entry that gives only a `value` (no `priors`) gets uniform priors; F6 depends on this |
| `countingEvaluator(inner)` | Records every call's batch size and every evaluated state's history and FEN, and rejects if it ever receives a terminal state or a batch whose size is not 1 |
| `throwingEvaluator(inner, after, error, mode)` | Behaves like `inner` for `after` calls, then either throws synchronously or returns a rejected promise, according to `mode` |
| `faultyEvaluator(kind)` | Returns one malformed evaluation (§13, F7) |
| `abortingEvaluator(inner, flag, onCall)` | Sets `flag.aborted = true` during call number `onCall` and otherwise defers to `inner` (F10) |

## 9. Integration adapter: `createSerialPuctSearch()`

### 9.1 Signature

```ts
// src/mcts/search.ts (planned)
/** The serial CPU PUCT search as the contract's Search; a drop-in replacement for createRandomMover() */
export function createSerialPuctSearch(): Search;
```

It takes no configuration: every setting arrives in `SearchParams` on each call. The returned function holds no state between calls (§4.2 rule 6).

### 9.2 Algorithm

```text
async search(start, params, evaluator, options = {})
  validateParams(params)                      // D18: unsupported-params or invalid-budget, before any evaluator call
  root = ChessState.fromSnapshot(start)       // ChessAdapterError('invalid-snapshot') propagates unchanged
  if root.status().kind !== 'ongoing': throw MctsError('terminal-root')
  mcts = await SerialMcts.create(root, evaluator, { puct: { exploration: params.exploration, unvisitedValue: params.unvisitedValue } })
  if root.legalMoveIds().length === 1: return report(mcts, 'only-move')    // U4; no yield, abort check or progress (U9)
  while mcts.simulations < params.nodes
    await options.yieldNow?.()                // lets the worker process a 'stop' message
    if options.signal?.aborted: break         // checked before every simulation, including the first
    await mcts.runSimulation()                // resolves only after its commit (§6.2)
    // D19: runs after the commit; a throw here propagates unchanged and ends the search
    options.onProgress?.(freeze({ nodes: mcts.simulations, best: chooseMove(mcts) }))   // U5
  return report(mcts, mcts.simulations === params.nodes ? 'budget' : 'aborted')

validateParams(params)
  algorithm === 'puct' and backend === 'cpu'   else unsupported-params
  moveTemperature === 0                        else unsupported-params (Stage 2C)
  nodes is a safe integer ≥ 1                  else invalid-budget
  // exploration and unvisitedValue are validated by SerialMcts.create through Stage 1
  // seed is not read: with τ = 0 and no root noise the search has no randomness

chooseMove(mcts)
  simulations ≥ 1 ? mcts.greedyAction()        // D12
                  : largest root prior, ties to the smaller MoveId   // U1
```

### 9.3 Mapping onto `SearchResult`

| Field | Value | Perspective and notes |
|---|---|---|
| `move` | `chooseMove(mcts)` | Always a member of `root.legalMoveIds()`; `controller.ts` re-checks it |
| `nodes` | `mcts.simulations` = Σ N(root,·) | Root evaluation excluded (D6). Equals `params.nodes` when `stopReason` is `budget` |
| `children` | One entry per legal root move: `{ move, visits: N, q, prior: P }` | Sorted by visits descending, then prior descending, then `MoveId` ascending. The same order as D12, so `children[0].move === move` whenever `nodes ≥ 1` |
| `children[i].q` | `meanActionValue` for N > 0; for N = 0, see U2 | From the **root** side to move's perspective, which is the perspective of the position the result describes (contract line 2). Positive means good for the engine |
| `rootWdl` | `mcts.rootWdl()`, the evaluator's root WDL (D17, U3) | Root side to move's perspective, which is what `wdlForWhite(report.rootWdl, root.sideToMove)` assumes |
| `stopReason` | `'budget'` if `simulations === params.nodes`; `'aborted'` if the loop stopped early; `'only-move'` per U4 | An abort raised during the last simulation still yields `'budget'`, because the budget was met. A root with one legal move returns `'only-move'` before any abort check, even if the signal is already set (U9) |

The result is a new, deep-frozen, plain object, so structured cloning through `postMessage` cannot carry anything internal.

### 9.4 Cancellation semantics (D16)

- The worker processes `stop` messages only while the search is suspended in `yieldNow()`. Awaiting a microtask-resolved `evaluate` does not let them run. `yieldNow()` is therefore awaited once per simulation, as the contract asks. The worker throttles real yields to one per 8 ms.
- Abort is checked only at simulation boundaries. A simulation whose evaluation is in flight completes and commits. A neural evaluation cannot be cancelled midway anyway, and this keeps D10 trivially true.
- **Zero-simulation abort (U1, approved).** If the signal is set at the first check, no simulation runs.
  - The only evaluator call is the root evaluation made by `create`, which `chooseMove` needs.
  - The result is `move` = the highest-prior root move, with ties to the smaller `MoveId`, plus `stopReason: 'aborted'`, `nodes: 0`, every child at `visits: 0`, and no `onProgress` call.
  - F10 cases a and e test this. Case e uses a root whose first simulation would reach a terminal leaf without calling the evaluator, so the test cannot pass by counting evaluator calls alone.
- An aborted search still resolves with a legal move, as `createRandomMover` does. Today the UI discards such results: `worker-host.ts` drops results for requests in its `stopping` set, and `controller.ts` ignores stale request ids. The contract still promises a `SearchResult`, though.
- **Responsiveness is not claimed as a bound.** After a stop message arrives, the search returns after at most the rest of one simulation plus one `yieldNow` round trip.
  - Stage 2A has not measured how long that takes. It depends on the chess.js replay cost (O(ply) per `play`), the tree depth and the evaluator's latency.
  - `worker-host.ts`'s `stopTimeoutMs` (1000 ms by default) is the host's recovery policy: if no result arrives in time, it restarts the worker. It is not a performance guarantee of the search, and no acceptance criterion depends on it.
  - Stage 2B may report measured simulation times as diagnostics only.
- **Overlapping searches.** `worker.ts` flags an older search as aborted and starts the new one without awaiting the old one. The two searches share nothing except the evaluator, which may therefore see one overlapping `evaluate` call per superseded search. This is noted for the evaluator owner; the search cannot prevent it.

### 9.5 Errors across the worker boundary

`worker.ts` posts `errorMessage(error)`, which is `error.message` only, and the UI shows it with a Retry button. `code`, `cause` and the error class are lost at the boundary. Therefore:
- Every `MctsError` message is self-contained and names what failed.
- `evaluator-failed` embeds the cause's message, for example `Evaluator failed: <cause.message>`.
- Stage 0 and Stage 1 errors propagate unchanged, so their codes stay testable in Node. Their existing messages are what the UI shows.
- The adapter never swallows an error and never substitutes a fallback move for a failure. A rejection becomes an `error` host message with the request id, which `controller.ts` turns into an engine error.

### 9.6 Contract compatibility versus engine activation

**Compatibility (delivered by Stage 2B).** `createSerialPuctSearch()` is exported from `src/index.ts` with the contract type `Search`. It satisfies the contract's documented rules on the `start` snapshot, the evaluator, values and perspective, cancellation, `yieldNow`, `onProgress` and the `SearchResult` shape. F9–F13 verify this in Node. Compatibility alone changes nothing a user can see.

**Activation (not in Stage 2B).** The UI runs whatever `Search` its registry and engine list name, and today none of them names this one:
- `app/engine/registry.ts:5` still assigns `createRandomMover()` to `modelSearch`.
- Even after a swap there, `modelSearch` runs only for a model engine, and `app/public/models.json` is `{ "models": [] }`, so no model is selectable.
- Every stub engine in `app/engine/stubs.ts` is a `createRandomMover` variant.

Activation therefore needs at least one UI-owned change:

| Change | Owner | Status |
|---|---|---|
| `app/engine/registry.ts:5`: `createRandomMover()` → `createSerialPuctSearch()`, plus a `models.json` entry for it to be reachable | The registry line carries `TODO(Ethan)`, but the file belongs to the merged UI | **Deferred** until the UI owner (Josh) agrees (U6). Not part of Stage 2B |
| A stub engine that runs PUCT with `UniformEvaluator` (`app/models.ts` `STUBS`, `app/engine/stubs.ts`), so the search can be played before any model exists | UI owner | **Proposed** to the UI owner. Not part of Stage 2B |
| Confirm the defaults in `app/game.ts` `searchParams` | UI owner, with the search owner's input | **No change needed**. Stage 2B supports them as they are (U7) |

**Stage 2B changes no file under `app/`.** Its correctness rests on the Node tests in §13, not on manual UI play.

## 10. Invariants

`assertTreeInvariants(search)` lives in `src/mcts/invariants.ts` and is exported for tests and debugging. It is synchronous. It walks the whole tree and throws `MctsError('invariant-violation')` with the path of the first violation. Every Stage 2B core test calls it after every simulation it performs, including the F7 backup-failure case. The checker's own tests (§16 step 4) do not go through a search. They call the module-level `checkTree(root, simulations)` on node trees built by hand, using real `ChessState`s and `initialEdgeStats`, with one deliberate corruption each. `assertTreeInvariants(search)` is a thin call to `checkTree`, so no production code exists only for testing.

### 10.1 Production traversal versus the independent checker

Two kinds of code in `src/mcts/` follow different arithmetic rules:

| | Production traversal | Invariant checker |
|---|---|---|
| Modules | `errors.ts`, `evaluation.ts`, `node.ts`, `serial.ts`, `report.ts`, `search.ts` | `invariants.ts` only |
| Role | Builds and reports the tree | An oracle that checks the tree after the fact |
| Backup, sign and visit arithmetic | **Forbidden** (D13, I12). All of it goes through `selectPuctAction`, `backupPath`, `terminalValue` and `initialEdgeStats` | **Required**. It recomputes the relationships in I3–I6 and I13 with its own sums, negations and comparisons |
| Calls to Stage 1 arithmetic (`backupPath`, `applyEdgeBackup`, `valueForPlayer`, `selectPuctAction`, `parentVisitCount`) | Only `selectPuctAction`, `backupPath`, `terminalValue` and `initialEdgeStats`, plus the non-arithmetic readers and validators `meanActionValue` and `validatePriorDistribution` | **None**, so a Stage 1 defect cannot validate itself. It may call the validator `assertEdgeStats` (I7) |
| Imported by production modules | — | **Never**. Production code must not depend on the checker, so the checker cannot become a second, divergent backup path |

The negation in I5 and I6 is therefore legitimate in `invariants.ts`, and the I12 grep applies only to the production modules.

| # | Invariant | Checked by |
|---|---|---|
| I1 | Every expanded node's edges are exactly `state.legalMoveIds()`, in that order, nonempty and without duplicates. A terminal node has no edges, and its `state.status()` is not `ongoing` | Checker |
| I2 | `edge.child === null` ⇔ `edge.stats.visits === 0` | Checker |
| I3 | For a nonterminal root, n(root) = `simulations` | Checker |
| I4 | For an expanded non-root node s with parent edge e, N(e) = 1 + n(s) | Checker |
| I5 | For a terminal node with parent edge e, W(e) = −N(e) · terminal.value, where `terminal.player` is the child's side to move and therefore the parent's opponent (checked by I8). This is exact, because each term is −1, 0 or +1 | Checker, own arithmetic (§10.1) |
| I6 | For an expanded non-root node s with parent edge e, W(e) = −(v(s) + Σ_b W(s,b)), with \|difference\| ≤ 1e-12 · max(1, N(e)). The fixtures use dyadic values, so they assert exact equality | Checker, own arithmetic (§10.1) |
| I7 | Every `stats` passes `assertEdgeStats` and is frozen (checker). The prior assigned at expansion never changes: every edge's `prior` in `describe()` is identical before and after each simulation. The checker keeps no record of the original priors, so this half is checked by the core tests | Checker + core tests |
| I8 | `child.state.history()` equals `parent.state.history()` plus `[action]`, `startFen` matches the root's, and `sideToMove` alternates | Checker |
| I9 | The evaluator gets exactly one `evaluate` call per expanded node, each with a batch of exactly one state, and is never called with a terminal state | `countingEvaluator` |
| I10 | A simulation that throws or rejects leaves `describe()` deep-equal to its value before the call, and leaves `simulations` unchanged. A simulation that succeeds returns a deeply frozen trace whose `path` matches the edges whose visit counts rose by 1 | Failure tests (F7) |
| I11 | Two runs with identical inputs give deep-equal `describe()` output, identical traces and deep-equal `SearchResult`s | Determinism test |
| I12 | The **production** modules of §10.1 contain no `Math.sqrt`, `Math.log` or `Math.log1p`, no visit increment, and no negation of a value. The only subtraction of value-like quantities is w − l in `wdlValue`. `invariants.ts` is exempt and is never imported by a production module | Grep and review (§17, criterion 4) |
| I13 | Every `ExpandedNode.value` equals `{ value: wdl.w − wdl.l, player: state.sideToMove }` | Checker, own arithmetic |

## 11. Failure modes

New error class `MctsError` (`src/mcts/errors.ts`) with a `code`. Stage 0 `ChessAdapterError` and Stage 1 `SearchError` are **propagated unchanged**, so their codes stay directly testable. The only exception is the evaluator, whose own exceptions are wrapped. Every message is self-contained (§9.5).

| Code | Raised when | Tree effect |
|---|---|---|
| `invalid-options` | Root not a `ChessState`, evaluator without `evaluate`, or options not an object. Malformed schedules raise Stage 1 `invalid-exploration` or `invalid-number`; `unvisitedValue` outside [−1, 1] raises `invalid-value` | No search is created |
| `unsupported-params` | `algorithm` ≠ `'puct'`, `backend` ≠ `'cpu'`, or `moveTemperature` ≠ 0 (adapter only) | No search is created; evaluator not called |
| `terminal-root` | Simulation, greedy choice or distribution requested on a terminal root; the adapter given a terminal root | None |
| `no-visits` | `greedyAction` or `visitDistribution` called with 0 simulations (the adapter never calls them then; see U1) | None |
| `invalid-budget` | `runSimulations` count is not a nonnegative safe integer, or `params.nodes` is not a safe integer ≥ 1 | None |
| `invalid-evaluation` | The `evaluate` result is not a length-1 array of objects, priors are not a `Map`, the key set ≠ the legal set, or the WDL is malformed (§8.2) | Unchanged (D10) |
| `evaluator-failed` | `evaluate` threw or its promise rejected; the original error is attached as `cause` and its message embedded | Unchanged |
| `reentrant-call` | `runSimulation` or `runSimulations` called while a simulation is pending, from inside `evaluate` or concurrently | Unchanged |
| `invariant-violation` | `assertTreeInvariants` found a violation, or `backupPath` returned a result of the wrong length (§6.2 phase 3). Either indicates a bug | Not applicable for the checker; unchanged for the phase 3 check |
| Stage 0 `invalid-snapshot` | The adapter's `start` cannot be replayed | No search is created |
| Stage 1 `invalid-distribution`, `invalid-prior`, `invalid-number`, `invalid-value` | Evaluator priors fail validation | Unchanged |
| Stage 1 `non-finite-result` | Extreme but valid options overflow U | Unchanged |
| Stage 1 `invalid-visit-count` | N would exceed 2^53 − 1 | Unchanged |
| Errors thrown by `yieldNow` or `onProgress` (adapter only) | The `Search` promise rejects with **the same error object**, unwrapped. No further simulation, evaluator call, `yieldNow` or `onProgress` call follows. `onProgress` runs only after a commit (D19), so its failure cannot undo or half-apply a simulation. The adapter's tree is then dropped with the call. Through the worker, the UI shows the error's own message (F13) | Committed simulations stay committed; none is in progress |

## 12. Explicitly out of scope for Stage 2B

| Item | Source | Planned for |
|---|---|---|
| Temperature sampling π ∝ N^{1/τ} with τ ≠ 1, and `moveTemperature ≠ 0` | AGZ pp. 26–27 (P11) | Stage 2C, using `createRng(params.seed)` from `src/engine/rng.ts` |
| Root Dirichlet noise | AGZ p. 24, AZ17 α = 0.3 (P13, P14) | Stage 2C, same RNG |
| Tree reuse between moves | AGZ pp. 26–27 (Q7, P15) | Stage 2C; §4.2 rule 2 already allows it, but the stateless `Search` (§4.2 rule 6) would need a cache keyed by snapshot |
| Resignation | AGZ p. 27 | Not planned; the UI has human resignation only |
| Virtual loss, parallel search, batches larger than 1 | AGZ p. 26 (P16), PMCTS | GPU stages |
| Neural evaluator, policy-index mapping | AZ17 Table S2 (F4) | Inference stage (`TODO(Gordon)`); Stage 2B only consumes the contract type |
| Search-derived W/D/L | No cited source | Not planned; see U3 |
| Transposition table or DAG | AGZ p. 27 (Q6), unspecified | Not planned (§5.1) |
| Game-length cap | AZ17 item 5 (Q10) | Self-play stage, if any |
| PMCTS particles or stochastic selection | PMCTS Algs. 1–2 | Not serial PUCT; separate stage |
| Any change to `app/`, `src/engine/` or the contract, including the `registry.ts` swap that would activate the search | — | Separate changes, after the UI owner agrees (§9.6, U6) |

## 13. Fixtures

Every fixture uses `exploration = { kind: 'constant', cPuct: 1 }` and `unvisitedValue = 0` unless stated otherwise.
- Core fixtures (F1–F8) call `assertTreeInvariants` after every simulation. They also check that every prior in `describe()` is unchanged (I7).
- Adapter fixtures (F9–F13) cannot reach the adapter's private tree. They assert on `SearchResult`, on call counts and on callback payloads. Their expected visits and Q values are the F5 numbers, which the core fixtures check with invariants.

- The chess facts (legal-move counts, which children are terminal and why) were confirmed against the real Stage 0 adapter on 2026-11-09 with a read-only script outside the repository.
- The PUCT scores below were derived by hand from AGZ's formula and cross-checked numerically. Every selection margin is at least 0.04, so float rounding cannot change any choice.
- Values are dyadic rationals, so the expected W values are exact. Scripted values reach the search as `wdlFromValue(v)`, and w − l reproduces v exactly.
- "Evaluator calls" counts `evaluate` calls. By I9, each call has exactly one state.

### F1. Root initialization and first simulations (legal moves, zero-visit handling)

- Root: `ChessState.initial()` (20 legal moves; the smallest `MoveId` is `a2a3`). Evaluator: `countingEvaluator(new UniformEvaluator())`, so v = 0.

| Step | Expected |
|---|---|
| After `create` | Evaluator calls = 1. Edges are the 20 `legalMoveIds()` in order, each with P = 1/20, N = 0 and W = 0. `rootStatistics()` gives `q: null` for all. `rootWdl()` = `{ w: 0.5, d: 0, l: 0.5 }`. `simulations` = 0. `greedyAction()` throws `no-visits` |
| Sim 1 | n = 0, so all scores are 0 and all priors equal. The trace is `['a2a3']` and the evaluator has been called 2 times. N(a2a3) = 1, W = +0 |
| Sim 2 | n = 1: U(a2a3) = 0.05·1/2 = 0.025 and U(unvisited) = 0.05. The trace is `['a2a4']` |
| After 20 sims | Each root edge N = 1, visited in `legalMoveIds()` order. Evaluator calls = 21. n(root) = 20 |

This detects: root evaluation counted as a simulation (I3), the root evaluated more than once, and Q of unvisited edges reported as a number. It does **not** detect n + 1, because with equal priors and values the visit order is the same either way. F5 covers that case.

### F2. Fifty-move rule, checkmate precedence and terminal leaves (checkmate fixture)

- Root: `7k/8/6K1/8/8/8/8/R7 w - - 99 80` (20 legal moves). `a1a8` is **checkmate** and every other child is a **fifty-move draw** (confirmed).
- Evaluator: `countingEvaluator(new UniformEvaluator())`, so P = 1/20 for each move.

| Step | Expected |
|---|---|
| Sims 1–6 | Traces `a1a2`, `a1a3`, …, `a1a7`, each of kind `terminal-new` with value 0. Each has N = 1, W = +0 |
| Sim 7 | `a1a8`, kind `terminal-new`. Leaf value −1 for black, so the white edge gets +1. N = 1, W = 1 |
| Sims 8–50 | Always `a1a8`, kind `terminal-revisit`. At sim 50 (n = 49) its score is 1.00795 against 0.35 for an unvisited edge |
| After 50 | N(a1a8) = 44, W = 44, Q = 1. `a1a2`…`a1a7` have N = 1; the other 13 edges have N = 0 and `q: null`. **Evaluator calls = 1.** `greedyAction()` = `a1a8`. `visitDistribution().get('a1a8')` = 44/50 |

This detects: evaluating terminal states, a draw classification where mate takes precedence, wrong terminal sign (the edge would get −1), and terminal values not reused on revisits.

### F3. Threefold repetition depends on history, not FEN (repetition fixture)

- Root A: `initial().play` over `g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1` (ply 7, black to move, 22 legal moves). Child `f6g8` is a **threefold draw**.
- Root A′: `ChessState.fromSnapshot(rootA.snapshot())`, which is the path the adapter takes. It must behave exactly like root A.
- Root B: `ChessState.fromFen(rootA.fen())`, the same position without history. Child `f6g8` is **ongoing** (confirmed).
- Evaluator: the root priors put P(f6g8) = 1 and 0 on the other 21 moves. Every other state gets uniform priors and value 0.5, so `wdl = { w: 0.75, d: 0, l: 0.25 }`. It is keyed by FEN for this fixture, so all roots get identical evaluations.

| Step | Root A and A′ | Root B |
|---|---|---|
| `create` | Evaluator calls = 1 | Evaluator calls = 1 |
| Sim 1 | `f6g8`, kind `terminal-new`, leaf value 0. Edge N = 1, W = +0. Evaluator calls = 1 | `f6g8`, kind `expanded`. The leaf value is 0.5 for white, so the black edge gets −0.5. Evaluator calls = 2 |

This detects: building the child from FEN, a node identity that drops history, a missing pre-root history, and a snapshot round trip that loses history.

### F4. Stalemate versus mate among siblings (stalemate fixture)

- Root: `7k/8/6K1/8/8/8/8/5Q2 w - - 0 1` (27 legal moves). `f1f7` and `f1c4` are **stalemate**, and `f1f8` is **checkmate** (confirmed).
- Root priors: P(f1f7) = P(f1f8) = 0.5, and 0 for the others. Every other state gets uniform priors and value 0.

| Sim | n | Scores | Choice | After |
|---|---|---|---|---|
| 1 | 0 | All 0; priors tie at 0.5; `f1f7` < `f1f8` | `f1f7` (stalemate) | N = 1, W = +0 |
| 2 | 1 | `f1f7`: 0 + 0.5·1/2 = 0.25; `f1f8`: 0 + 0.5·1/1 = 0.5 | `f1f8` (mate) | N = 1, W = 1 |
| 3 | 2 | `f1f7`: 0.35355; `f1f8`: 1 + 0.35355 = 1.35355 | `f1f8` | N = 2, W = 2 |

- Evaluator calls = 1 throughout.
- A separate case covers stalemate at the root: `7k/5Q2/6K1/8/8/8/8/8 b - - 0 1` has `rootValue()` = {0, 'b'}, `rootWdl()` = `null`, every member behaves as in §7.3, and evaluator calls = 0.
- So does checkmate at the root: fool's mate (`f2f3 e7e5 g2g4 d8h4` from the initial position) has `rootValue()` = {−1, 'w'} and evaluator calls = 0.

### F5. Multi-ply backup with alternating signs (hand trace)

- Root: `ChessState.initial()`.
- Scripted evaluator keyed by the move path. Unlisted moves have prior 0. Unlisted states get uniform priors and value 0, but none is reached.

| Path | Side to move | Priors | Value (for the side to move) |
|---|---|---|---|
| (root) | w | e2e4 0.75, d2d4 0.25 | 0, so `wdl = { w: 0.5, d: 0, l: 0.5 }` (reported, never backed up) |
| `e2e4` | b | e7e5 1 | +0.25 |
| `d2d4` | b | d7d5 1 | −0.5 |
| `d2d4 d7d5` | w | c2c4 1 | +0.125 |
| `d2d4 d7d5 c2c4` | b | e7e6 1 | −0.375 |
| `e2e4 e7e5` | w | g1f3 1 | −0.25 |

| Sim | Root scores (e2e4 / d2d4; the others are 0) | Trace | Leaf value (for its mover) | Updates (N, W after the update) |
|---|---|---|---|---|
| 1 | 0 / 0, prior tie-break | `e2e4` | +0.25 (b) | root·e2e4 (1, −0.25) |
| 2 | 0.125 / 0.25 | `d2d4` | −0.5 (b) | root·d2d4 (1, 0.5) |
| 3 | 0.28033 / 0.67678 | `d2d4 d7d5` | +0.125 (w) | root·d2d4 (2, 0.625); d2d4·d7d5 (1, −0.125) |
| 4 | 0.39952 / 0.45684; at `d2d4`, d7d5 scores 0.375 against 0 for the others | `d2d4 d7d5 c2c4` | −0.375 (b) | root·d2d4 (3, 1.0); d2d4·d7d5 (2, −0.5); d2d4d7d5·c2c4 (1, 0.375) |
| 5 | 0.5 / 0.45833 | `e2e4 e7e5` | −0.25 (w) | root·e2e4 (2, −0.5); e2e4·e7e5 (1, 0.25) |

Final checks:
- n(root) = 5 = 2 + 3.
- I4: N(root·d2d4) = 3 = 1 + n(d2d4) = 1 + 2, and N(d2d4·d7d5) = 2 = 1 + 1.
- I6: W(root·d2d4) = −(−0.5 + (−0.5)) = 1.0, and W(d2d4·d7d5) = −(0.125 + 0.375) = −0.5.
- Evaluator calls = 6. `greedyAction()` = `d2d4`.

The trace at sim 4 covers a depth-3 path with three alternating signs, and sim 5 shows an earlier subtree being revisited. A missing negation, a doubled negation, a value applied from the wrong perspective or an off-by-one N each changes at least one of these numbers. Substituting n + 1 for n changes the sim 4 choice: the root scores become 0.5 for `e2e4` against 0.47917 for `d2d4`.

**WDL variant.** The same fixture is run a second time with the `d2d4` entry given `wdl = { w: 0.125, d: 0.25, l: 0.625 }` in place of `wdlFromValue(−0.5)`. Since w − l = −0.5, every number above must be identical. This detects a value derived as w alone, as w − l − d, or as 2w − 1, all of which differ when d ≠ 0.

### F6. Transpositions remain separate nodes (transposition fixture)

- Root: `ChessState.initial()`.
- Scripted priors:

| Node | Priors |
|---|---|
| root | g1f3 0.5, b1c3 0.5 |
| `b1c3` | g8f6 1 |
| `g1f3` | g8f6 1 |
| `b1c3 g8f6` | g1f3 1 |
| `g1f3 g8f6` | b1c3 1 |

- Values: every state 0 except `b1c3 g8f6 g1f3` = +0.25 and `g1f3 g8f6 b1c3` = −0.25, both for black. These two entries give no priors, so the helper gives them uniform priors (§8.2); without that rule their all-zero priors would fail `validatePriorDistribution` when sims 5 and 6 expand them.

| Sim | Root scores (b1c3 / g1f3) | Trace |
|---|---|---|
| 1 | tie, then the smaller `MoveId` | `b1c3` |
| 2 | 0.25 / 0.5 | `g1f3` |
| 3 | 0.35355 / 0.35355, exact tie | `b1c3 g8f6` |
| 4 | 0.28868 / 0.43301 | `g1f3 g8f6` |
| 5 | 0.33333 / 0.33333, exact tie | `b1c3 g8f6 g1f3` |
| 6 | 0.19618 / 0.37268 | `g1f3 g8f6 b1c3` |

Expected:
- The two depth-3 nodes have **equal `fen()`**, confirmed as `rnbqkb1r/pppppppp/5n2/8/8/2N2N2/PPPPPPPP/R1BQKB1R b KQkq - 3 2`, but different `history()`. They are distinct objects.
- Their parent edges hold (N = 1, W = −0.25) and (N = 1, W = +0.25) respectively.
- root·b1c3 = (3, −0.25) and root·g1f3 = (3, +0.25).
- Evaluator calls = 7. A transposition table would give 6 and merge the statistics.

### F7. Atomic failure and evaluator contract

Faulty evaluation kinds and their expected codes:

| Kind | Expected code |
|---|---|
| A legal move missing from `priors` | `invalid-evaluation` |
| An extra key in `priors` | `invalid-evaluation` |
| `priors` not a `Map` | `invalid-evaluation` |
| A result array of length 0, or of length 2 | `invalid-evaluation` |
| A result element that is not an object | `invalid-evaluation` |
| Priors summing to 0.9 | `invalid-distribution` |
| A prior of NaN | `invalid-number` |
| WDL summing to 0.9, a negative component, a component above 1, a NaN component, or a missing `wdl` | `invalid-evaluation` |
| `evaluate` throws synchronously, or returns a rejected promise | `evaluator-failed`, with `cause` set and the cause's message embedded |

For each kind, the test:
1. builds a search with a good evaluator and runs 3 simulations;
2. switches the inner evaluator to faulty, either by closure or with `throwingEvaluator(after = 4)`;
3. expects the documented code from the rejected `runSimulation()`;
4. asserts `describe()` and `simulations` are unchanged (I10);
5. switches back and runs one simulation, which must produce the same trace as an uninterrupted search's 4th simulation.

The same kinds applied to the **root** evaluation make `SerialMcts.create` reject with the same codes.

**Failure after the evaluation (backup).** This checks that a failure in phase 3, after a successful evaluation, also leaves the tree untouched.
- **Why injection is needed.** No public input can make `backupPath` fail once phase 2 has succeeded:
  - the players always alternate
  - the leaf value has already been validated
  - N cannot approach 2^53 within any feasible test

  A phase 3 failure is therefore a defense against bugs, and it can only be provoked by injection.
- **No production seam.** The test file partially mocks Stage 1's `value.js` module with Vitest's `vi.mock(path, async (importOriginal) => ({ ...real, backupPath: wrapped }))`.
  - `wrapped` throws a unique `Error` on a chosen call and otherwise defers to the real `backupPath`.
  - Vitest substitutes the module for every importer, including importers that reach it through `src/search/index.js`. A probe outside the repository confirmed this with both `.ts` and `.js` specifiers on 2026-11-09 (§18.4).
  - This needs no production code and no new dependency; Vitest 4.1.12 is already a dev dependency.
- **Setup:** the F5 core search, with 3 simulations run normally. The wrapper is then armed to throw on its next call, which is simulation 4's backup.
- **Expected:**
  - `runSimulation()` rejects with **the injected error object**, unwrapped, because Stage 1 errors propagate unchanged (§11).
  - Evaluator calls = 5: the root plus four leaves. Simulation 4's leaf was evaluated before the backup failed.
  - `simulations` = 3, `describe()` deep-equals its value after simulation 3, and the `d2d4 d7d5` node's `c2c4` edge still has `child: null`.
  - `assertTreeInvariants` passes.
- **Afterwards:** with the wrapper disarmed, simulation 4 yields the uninterrupted trace `d2d4 d7d5 c2c4`, with evaluator calls = 6, because the discarded leaf is evaluated again. After simulation 5, the root statistics equal F5's final values: e2e4 (2, −0.5) and d2d4 (3, 1.0).
- This test lives in its own file, `test/mcts/backup-failure.test.ts`, because `vi.mock` applies to the whole file.

**Successful commit.** After every successful simulation in F1, F5 and F6:
- `Object.isFrozen` holds for the trace, its `path` and its `leafValue`.
- `trace.path` equals the sequence of edges whose visit counts rose by exactly 1 compared with the previous `describe()`.
- An attempt to assign to `trace.path[0]` throws in strict mode, and the tree is unchanged by it.

Two reentrancy tests expect `reentrant-call` with the tree unchanged:
- One calls `search.runSimulation()` from inside `evaluate`.
- One calls `runSimulation()` twice without awaiting the first. The second call rejects, and the first completes normally.

### F8. Determinism and isolation

- F5 run twice gives deep-equal `describe()` and identical traces.
- F5 run with an evaluator that resolves after a varying number of macrotask ticks (`setTimeout(0)` chains of length 0 to 3, chosen by call index) gives the same `describe()` as the immediate evaluator. This shows that timing does not affect the tree.
- After any fixture, the root `ChessState` passed to `create` is unchanged: its `history()` and `fen()` are as before.
- The caller's evaluator tables are not mutated.

### F9. Adapter round trip (drop-in for `createRandomMover`)

- Input: `createSerialPuctSearch()(ChessState.initial().snapshot(), params, F5 evaluator)` with `params = { algorithm: 'puct', backend: 'cpu', nodes: 5, exploration: { kind: 'constant', cPuct: 1 }, unvisitedValue: 0, moveTemperature: 0, seed: 42 }` and no options.
- Expected `SearchResult`:

| Field | Expected |
|---|---|
| `move` | `d2d4` |
| `nodes` | 5 |
| `stopReason` | `'budget'` |
| `rootWdl` | `{ w: 0.5, d: 0, l: 0.5 }` |
| `children.length` | 20, and each legal root move appears exactly once |
| `children[0]` | `{ move: 'd2d4', visits: 3, q: 1/3, prior: 0.25 }`; `q` is checked with `toBe(1 / 3)`, the same float operation |
| `children[1]` | `{ move: 'e2e4', visits: 2, q: −0.25, prior: 0.75 }` |
| `children[2..19]` | `visits: 0`, `prior: 0`, `q: 0` (U2: `params.unvisitedValue`), in `MoveId` order starting with `a2a3` |
| U2 cross-check | Separate call: the same inputs with `unvisitedValue: -0.5` and `nodes: 1`. At n = 0 every score is −0.5, so the prior tie-break takes `e2e4`. Expected: `children[0]` = `{ move: 'e2e4', visits: 1, q: -0.25, prior: 0.75 }`, and every other child, `d2d4` included, has `visits: 0` and `q: -0.5` |

- The visits sum to `nodes`, and `children[0].move === move`, as `test/engine/stubs.test.ts` requires of the stub.
- Running it again with `seed: 7` gives a deep-equal result: the seed has no effect at τ = 0.
- `structuredClone(result)` deep-equals `result`, so it survives `postMessage`.
- **Q perspective.** With F3 root A′ (black to move) and 1 simulation, `children` for `f6g8` has q = 0. With root B, the same child has q = −0.5. This confirms that `q` is from the root mover's perspective.

### F10. Cancellation

All cases use the F5 evaluator and `nodes: 5`. `yieldNow` is a counting stub that resolves immediately.

| Case | Abort trigger | `nodes` | `move` | `stopReason` | Root visits (e2e4 / d2d4) | Evaluator calls | `yieldNow` calls |
|---|---|---|---|---|---|---|---|
| a | `signal.aborted` already true | 0 | `e2e4` (largest prior, U1) | `aborted` | 0 / 0 | 1 | 1 |
| b | `yieldNow` sets the flag on its 4th call | 3 | `d2d4` | `aborted` | 1 / 2; q(d2d4) = 0.3125 | 4 | 4 |
| c | `abortingEvaluator` sets the flag during evaluator call 5, which is simulation 4 | 4 | `d2d4` | `aborted` | 1 / 3 | 5 | 5 |
| d | `abortingEvaluator` sets the flag during evaluator call 6, which is the last simulation | 5 | `d2d4` | `budget` | 2 / 3 | 6 | 5 |
| e | F2 root (`7k/8/6K1/8/8/8/8/R7 w - - 99 80`), `countingEvaluator(new UniformEvaluator())`, `nodes: 50`, `signal.aborted` already true | 0 | `a1a2` (all priors 1/20; smallest `MoveId`) | `aborted` | all 20 children at 0 | 1 | 1 |

In every case, `onProgress` is supplied as a recording callback.

**No simulation after an already-set abort (cases a and e).**
- `onProgress` is never called.
- Every child has `visits: 0`.
- `countingEvaluator` recorded exactly one state, whose `history()` equals the root's.
- In case e, the first simulation would have taken `a1a2` to a fifty-move-draw leaf **without** an evaluator call (F2, sim 1). So a mistaken simulation would leave the evaluator count at 1 but give `a1a2` one visit and trigger one `onProgress` call. The visit and callback assertions catch it.
- Each child's `q` is 0 (U2), and `children[0].move === move`.

**Other cases.**
- Case c shows that an in-flight simulation commits (D16).
- Case d shows that `budget` wins when the budget is met.
- In cases b–d, `onProgress` is called exactly `nodes` times with `nodes` = 1, 2, …, and its `best` after the last call equals the adapter's `move`. Each payload is frozen.
- No case asserts wall-clock time (§9.4).

### F11. Only legal move

- Root: `k7/8/8/8/8/8/1r6/K7 w - - 0 1`, which has 1 legal move, `a1b2` (the same position as `test/engine/stubs.test.ts`; confirmed). Evaluator: `countingEvaluator(new UniformEvaluator())`, `nodes: 100`.
- Expected (U4, approved):
  - `stopReason: 'only-move'`, `nodes: 0`, evaluator calls = 1
  - one child `{ move: 'a1b2', visits: 0, q: 0, prior: 1 }`, and `move` = `a1b2`
  - `yieldNow` and `onProgress` are never called
- **F11b (U9).** Same input with `signal.aborted` already true. The result is identical, including `stopReason: 'only-move'`, because the early return precedes the first abort check.

### F12. Parameter validation and rejected inputs

| Input | Expected | Evaluator calls |
|---|---|---|
| `moveTemperature: 1` | `unsupported-params` | 0 |
| `algorithm: 'pmcts'` or `backend: 'gpu'` (through a cast) | `unsupported-params` | 0 |
| `nodes: 0`, `nodes: 1.5`, `nodes: NaN` | `invalid-budget` | 0 |
| `unvisitedValue: 2` | Stage 1 `invalid-value` | 0 |
| `exploration: { kind: 'constant', cPuct: -1 }` | Stage 1 `invalid-exploration` | 0 |
| A snapshot containing an illegal move | Stage 0 `invalid-snapshot` | 0 |
| Fool's mate snapshot | `terminal-root` | 0 |
| A threefold snapshot (root A plus `f6g8`) | `terminal-root` | 0 |
| `PMCTS_V4_TABLE1_PUCT` with the F5 evaluator and `nodes: 5` | Resolves with a legal move and `nodes: 5`; the UI's actual defaults are accepted | 6 |

### F13. Callbacks that throw (progress and yield)

These cases use the F5 evaluator through `countingEvaluator`, `nodes: 5`, and a counting `yieldNow` that resolves immediately. Each thrown error is a unique `Error` instance.

| Case | Throwing callback | Expected rejection | Evaluator calls | `yieldNow` calls | `onProgress` calls and payloads |
|---|---|---|---|---|---|
| a | `onProgress` throws on its 3rd call | The same error object (`toBe`), not wrapped | 4 | 3 | 3: `{ nodes: 1, best: 'e2e4' }`, `{ nodes: 2, best: 'e2e4' }`, `{ nodes: 3, best: 'd2d4' }` |
| b | `yieldNow` throws on its 2nd call | The same error object, not wrapped | 2 | 2 | 1: `{ nodes: 1, best: 'e2e4' }` |

Derivation of case a:
- After simulation 1, only `e2e4` is visited.
- After simulation 2, `e2e4` and `d2d4` each have N = 1, so the tie goes to the larger prior, `e2e4`.
- After simulation 3, `d2d4` has N = 2. These are the F5 root statistics.

What this shows:
- The third payload reports `nodes: 3`, so simulation 3 had committed before the callback ran.
- No evaluator, `yieldNow` or `onProgress` call follows a throw: the counts stop at the values above.
- The rejection carries the callback's own message, which is what the worker posts.

The committed simulations cannot be rolled back. They are complete, and the adapter discards its tree with the failed call.

## 14. Module boundaries and file-level interfaces

```text
src/mcts/                      new in Stage 2B
  errors.ts       MctsError, MctsErrorCode
  evaluation.ts   internal: readEvaluation(state, evaluator) → { priors: number[], value, wdl }; wdlValue(wdl) = w − l
  node.ts         internal: SearchNode, ExpandedNode, TerminalNode, TreeEdge, prepareNode(state, evaluator)
  serial.ts       SerialMcts, MctsOptions, SimulationTrace
  report.ts       RootEdgeStatistics, TreeView; rootStatistics, visitDistribution, greedyAction, describe (pure readers over nodes)
  invariants.ts   assertTreeInvariants(search), which calls the module-level checkTree(root, simulations);
                  the independent checker of §10.1, never imported by the modules above
  search.ts       createSerialPuctSearch (the contract Search adapter, §9)
  index.ts        public surface; node.ts and evaluation.ts are not exported, and neither is checkTree;
                  no type named Evaluator, Evaluation or Wdl
src/index.ts      + export * from './mcts/index.js'; the "do not exist yet" comment is updated
test/helpers/mcts.ts           wdlFromValue, scriptedEvaluator, countingEvaluator, throwingEvaluator, faultyEvaluator, abortingEvaluator
test/mcts/
  create.test.ts               F1 creation, F4 terminal roots, options validation
  simulation.test.ts           F1 sims, F5 (both variants), I2–I6 and I13 per step
  terminal.test.ts             F2, F3, F4
  transposition.test.ts        F6
  failure.test.ts              F7 (evaluator kinds, successful commit), budget, reentrancy
  backup-failure.test.ts       F7 backup-failure case; the only file that uses vi.mock (§13)
  invariants.test.ts           checkTree on hand-built corrupted node trees, one per invariant
  report.test.ts               rootStatistics, visitDistribution, greedyAction tie-break, zero-visit q = null
  determinism.test.ts          F8
  search.test.ts               F9, F10, F11, F11b, F12, F13
```

### 14.1 Dependency rule

| Module | May import | Must not import |
|---|---|---|
| `src/chess/` | chess.js | `search`, `mcts`, `engine` |
| `src/search/` | `chess` (types and `compareMoveIds`) | `mcts`, `engine` |
| `src/engine/` | `chess`, `search` (types), as at `c7d6659` | `mcts` |
| `src/mcts/` core production modules (`errors`, `evaluation`, `node`, `serial`, `report`) | `chess`, `search`, `engine` (types from `contract.ts` only) | chess.js, `engine/stubs.ts` (tests may use `UniformEvaluator`; production code may not), `mcts/invariants.ts`, `mcts/search.ts` |
| `src/mcts/search.ts` (contract adapter) | `chess`, `engine` (types), and the core only through the members of `SerialMcts`, `MctsError` and the report types | `node.ts`, `evaluation.ts`, `invariants.ts`, and Stage 1 arithmetic. The adapter computes nothing that the core already reports |
| `src/mcts/invariants.ts` | `chess`, `search` (`assertEdgeStats` only, plus types), internal `mcts` types and `errors.ts` | Stage 1 arithmetic (§10.1) |
| `app/` | `src/index.js` | — (**unchanged by Stage 2B**; activation is deferred, §9.6) |

`src/chess/`, `src/search/` and `src/engine/` are **unchanged** in Stage 2B: `git diff c7d6659 -- src/chess src/search src/engine` must be empty. Stage 2B needs three module-internal Stage 1 helpers (`assertUnitValue`, `assertEdgeStats`, `assertExplorationSchedule`). It imports them by relative path instead of widening Stage 1's public surface. The architecture review conditionally approved this (§18.1); Stage 1's public surface stays unchanged.

### 14.2 Public types (planned signatures)

```ts
import type { Evaluator, Search, Wdl } from '../engine/contract.js';

export interface MctsOptions {
  /** Passed unchanged to Stage 1 selectPuctAction; no default is provided */
  readonly puct: PuctOptions;
}

export interface SimulationTrace {
  /** Actions from the root to the leaf */
  readonly path: readonly MoveId[];
  /** 'expanded' for a newly evaluated node, 'terminal-new' or 'terminal-revisit' for a terminal leaf */
  readonly kind: 'expanded' | 'terminal-new' | 'terminal-revisit';
  /** The backed-up leaf value, for the player to move at the leaf */
  readonly leafValue: PerspectiveValue;
}

export interface RootEdgeStatistics {
  readonly action: MoveId;
  readonly prior: number;
  readonly visits: number;
  readonly totalValue: number;
  /** meanActionValue for visited edges, null for unvisited edges */
  readonly q: number | null;
}

export interface TreeView {
  readonly history: readonly MoveId[];
  readonly fen: string;
  readonly kind: 'expanded' | 'terminal';
  /** Evaluator value (w − l) or terminal value, for the player to move */
  readonly value: PerspectiveValue;
  /** The evaluator's WDL for an expanded node, null for a terminal node */
  readonly wdl: Wdl | null;
  readonly edges: readonly {
    readonly action: MoveId;
    readonly prior: number;
    readonly visits: number;
    readonly totalValue: number;
    readonly child: TreeView | null;
  }[];
}

export class SerialMcts {
  static create(root: ChessState, evaluator: Evaluator, options: MctsOptions): Promise<SerialMcts>;
  readonly rootState: ChessState;
  get simulations(): number;
  get rootStatus(): GameStatus;
  rootValue(): PerspectiveValue;
  /** The root evaluator WDL, or null for a terminal root */
  rootWdl(): Wdl | null;
  runSimulation(): Promise<SimulationTrace>;
  runSimulations(count: number): Promise<void>;
  rootStatistics(): readonly RootEdgeStatistics[];
  /** Root visit counts divided by their sum, over every legal root move; this is π at τ = 1 */
  visitDistribution(): ReadonlyMap<MoveId, number>;
  /** argmax N(root, a); ties go to the larger prior, then the smaller MoveId */
  greedyAction(): MoveId;
  /** Deep-frozen plain-data copy of the whole tree, for tests and diagnostics */
  describe(): TreeView;
}

export function assertTreeInvariants(search: SerialMcts): void;

/** The serial CPU PUCT search behind the contract's Search type */
export function createSerialPuctSearch(): Search;
```

The only arithmetic in the production modules of `src/mcts/` that is not delegated to Stage 1 is listed below. The checker in `invariants.ts` has its own arithmetic by design (§10.1).
- `wdlValue`: w − l (§8.2)
- `greedyAction` and `visitDistribution`: a comparison of integer visit counts and N/Σ N, which is new behavior from AGZ "Play" and AZ17 Q11, not a copy of Stage 1 mathematics
- the adapter's sort comparator, which compares visits, priors and `MoveId`s
- the completed-simulation counter in `commit` (`simulations + 1`), which counts simulations, not visits

## 15. Traceability for Stage 2B (planned rows)

These rows will be merged into `docs/PAPER_TRACEABILITY.md` when Stage 2B is implemented.

| # | Behavior | Source | Origin | Fixture |
|---|---|---|---|---|
| T1 | A tree whose nodes have edges for all legal actions | AGZ p. 25 (Q1) | Paper | F1, I1 |
| T2 | No transposition merging; node identity is the history | AZG keys by board (Q13), not followed; AGZ's TT (Q6) is unspecified | Project | F3, F6 |
| T3 | Leaves are expanded on the first visit, and edges start at N = W = 0 with P = p_a | AGZ p. 26 (Q3), p. 27 (Q5) | Paper | F1, F5 |
| T4 | Selection delegates to `selectPuctAction` with n = Σ_b N(s,b) | AGZ p. 26; Stage 1 S10–S13 | Paper + Project | F1, F4, F5, F6 |
| T5 | Backup over the whole path via `backupPath`, with alternating signs | AGZ p. 26 (Q4); AZG lines 67–69 | Paper + Reference code | F5, I5, I6 |
| T6 | Rules determine termination and score terminal leaves; no evaluator call | AZ17 item 2 (Q8); AGZ p. 22; AZG lines 77–81 | Paper + Reference code | F2, F3, F4, I9 |
| T7 | Threefold repetition and the fifty-move rule are terminal draws | AZ17 Representation (Q9); CJS (R10, R11); deviates from FIDE Arts. 9.2, 9.3 | Paper + Library | F2, F3 |
| T8 | Checkmate takes precedence over a simultaneous fifty-move draw | FIDE Art. 5.1.1; Stage 0 R8 | Project | F2 |
| T9 | Pre-root history counts toward repetition, including through the snapshot the UI sends | AZ17 Table S1 (Q12) motivates history; mechanism is Stage 0 R15 | Project + Contract | F3 |
| T10 | The root is evaluated at creation, not as a simulation; `nodes` counts simulations | AZG differs (Q15) | Project | F1, F9, I3 |
| T11 | A terminal root throws `terminal-root` for simulation and move choice | — | Project | F4, F12 |
| T12 | Unvisited Q is `unvisitedValue` in selection and `null` in core reports; mapped to a number at the contract boundary | AGZ p. 26 (Q3); Stage 1 S5; `RootChild.q: number` | Paper + Project + Contract | F1, F2, F9 |
| T13 | Evaluator: contract type, batch of one, exact legal support, validated and never rescaled; WDL validated | AZ17 Representation (mask and renormalize); Stage 1 S14; `contract.ts` | Contract + Project | F7 |
| T14 | Atomic simulations, including across the awaited evaluation; trace built before a nonthrowing commit | — | Project | F7 (including the backup-failure and successful-commit cases), F8, I10; commit structure by review |
| T15 | Greedy final move by visit count with a deterministic tie-break | AZ17 Configuration (Q11); AZG breaks ties randomly (Q16); `moveTemperature: 0` | Paper + Project + Contract | F2, F5, F9 |
| T16 | π at τ = 1 over root visits | AGZ pp. 26–27 | Paper | report tests |
| T17 | Leaf value v = w − l from the contract's side-to-move WDL | AZ17 z ∈ {−1, 0, +1}, so E[z] = w − l; WDL is Contract | Project + Contract | F5 WDL variant, I13 |
| T18 | Cooperative cancellation at simulation boundaries; an aborted search still returns a legal move; a zero-simulation abort returns the highest-prior move and runs no simulation (roots with two or more legal moves; one legal move follows U4 and U9) | `contract.ts` `SearchOptions`; `registry.ts` TODO | Contract + Project | F10 (cases a and e) |
| T19 | Unsupported temperatures, algorithms and backends are rejected, not ignored | — | Project | F12 |
| T20 | Progress callbacks run after the commit; a throwing `onProgress` or `yieldNow` rejects the search unchanged and stops all further work | `contract.ts` `SearchOptions` | Contract + Project | F13 |
| T21 | The invariant checker is an independent oracle with its own arithmetic; production traversal has none | — | Project | §10.1, I12, criterion 4 |

## 16. Implementation plan for Stage 2B

Each step ends with `npm run check` passing.

| Step | Work | Tests added |
|---|---|---|
| 1 | `errors.ts`, `evaluation.ts` (`readEvaluation` with exact support, WDL validation, `wdlValue` and Stage 1 validation) | Contract tests for each malformed evaluation (§13, F7 table) |
| 2 | `node.ts` `prepareNode`: terminal versus expanded, and edge creation from `initialEdgeStats` | Terminal classification for checkmate, stalemate, threefold, fifty-move and insufficient material; no evaluator call on terminal states |
| 3 | `serial.ts` async `create` and `runSimulation` exactly as §6.2, with the `pending` guard, trace construction in phase 3 and a separate `commit` | F1, F5, F7 successful-commit checks |
| 4 | `invariants.ts` (independent checker, §10.1): `checkTree` plus the thin `assertTreeInvariants` | `invariants.test.ts`: `checkTree` rejects one hand-built corrupted tree per invariant and accepts the uncorrupted tree; `backup-failure.test.ts` (F7, via `vi.mock`) |
| 5 | `report.ts` | Zero-visit `q: null`, the `visitDistribution` sum, the `greedyAction` tie-break, `no-visits` |
| 6 | F2, F3, F4, F6, F7, F8 | as listed |
| 7 | `search.ts` adapter (§9) | F9, F10, F11, F11b, F12, F13 |
| 8 | Exports, `src/index.ts` comment, README stage section and "Engine contract" note, merge §15 into `PAPER_TRACEABILITY.md`. The README must state that the search is contract-compatible but not yet active in the UI (§9.6) | Export surface test, including that `Evaluator` still resolves to the contract type |
| 9 | Mutation probes (§17) and an audit package as for Stage 1 | — |

The `app/engine/registry.ts` swap is not a Stage 2B step. It follows, as a separate change, once the UI owner agrees (U6).

## 17. Acceptance criteria for Stage 2B

Each criterion names how it is checked: **T** for an automated test or command, **G** for a grep, **R** for review.

1. **T.** `npm run check` and `npm run typecheck:app` pass. The 314 existing tests are unchanged and still pass, plus all new Stage 2B tests.
   - **Precondition:** run `npm ci` first. On 2026-11-09 the local `node_modules` predated the UI merge and lacked `@lichess-org/chessground`, although `package-lock.json` pins 10.5.0.
   - As a result, `npm run typecheck:app` fails at `c7d6659` with five errors, all in `app/board.ts`. This is an environment gap, not a code defect, and it is unrelated to Stage 2B. It must be cleared before this criterion can be judged (§18.4).
2. **T.** These conditions hold:
   - `git diff --exit-code c7d6659 -- src/chess src/search src/engine test/chess test/search test/engine app package.json package-lock.json` reports no change. Stage 2B changes no UI-owned file, no contract file and no dependency.
   - The only tracked files Stage 2B changes outside `src/mcts/`, `test/mcts/` and `test/helpers/mcts.ts` are `src/index.ts`, `README.md`, `docs/PAPER_TRACEABILITY.md` and this specification, as `git diff --name-only c7d6659` shows.
3. **T.** Fixtures F1–F13 and F11b pass with the exact values in §13. Every Stage 2B core test calls `assertTreeInvariants` after every simulation, and checks that every prior is unchanged (I7). `checkTree`'s own corruption tests are the only invariant tests that do not run a search (§10).
4. **G.** In the production modules of §10.1, which exclude `invariants.ts`, a grep finds none of the following (I12):
   - `Math.sqrt`, `Math.log` or `Math.log1p`
   - `visits + 1` or `visits++`
   - a unary minus applied to a value or `totalValue`
   - `Math.random`, `Date.now` or `performance`
   - an import of `invariants`
   - (in `search.ts`) an import of `node`, `evaluation` or any Stage 1 arithmetic (§14.1)

   Also **G:** no file under `src/` exists only for tests, and `vi.mock` appears only in `test/mcts/backup-failure.test.ts`.

   Additional checks:
   - **G + R.** The only subtraction of values is in `wdlValue`.
   - **G.** Each of `selectPuctAction`, `backupPath`, `terminalValue`, `initialEdgeStats` and `validatePriorDistribution` is called from a production module.
   - **G.** `invariants.ts` imports none of `backupPath`, `applyEdgeBackup`, `valueForPlayer`, `selectPuctAction` or `parentVisitCount`.
5. **T.** Mutation probes, each applied temporarily and then reverted, must each fail at least one named test:
   - backing up v without perspective conversion (F5)
   - deriving v as w, or as w − l from the opponent's perspective (F5 WDL variant, F5)
   - counting the root evaluation as a simulation (F1, I3)
   - building child states from `fen()`, or the adapter's root from `fromFen` (F3, F9 Q-perspective case)
   - keying nodes by FEN, as a transposition table (F6)
   - calling the evaluator on terminal states (F2, I9)
   - attaching the new child before the evaluation resolves (F7)
   - writing any statistic before `backupPath` returns (F7 backup-failure case)
   - reporting Q = 0 for unvisited edges in `rootStatistics` (F1)
   - a greedy tie-break by array order (F5, F9)
   - skipping `yieldNow`, or the abort check (F10 cases a, b, e)
   - checking abort only after the first simulation (F10 case e)
   - calling `onProgress` before `runSimulation` resolves (F10 progress payloads, F13)
   - catching or wrapping an `onProgress` or `yieldNow` error (F13)
   - sorting `children` by array order (F9)
6. **R.** The comment conventions are unchanged from Stage 1: one thought per `//` line, no trailing periods, accurate TSDoc, and no teammate names in code.
7. **G + R.** No neural inference, GPU code, randomness, temperature, Dirichlet noise or tree reuse.
8. **R.** Commit structure (D10, §6.2). This is review-only, because no black-box test can tell trace construction before the commit from after it:
   - `runSimulation` builds the frozen trace and resolves every target edge before calling `commit`.
   - `commit` contains only the three assignment forms shown in §6.2: no calls, no allocation and no getters.
   - Nothing that can throw follows `commit` before `return trace`.
   - `TreeEdge` objects are never frozen.
9. **G.** No acceptance test asserts wall-clock time. Stop latency is not an acceptance criterion (§9.4).

## 18. Review record and remaining decisions

### 18.1 Conditionally approved by the architecture review

| Item | Decision as specified | Where |
|---|---|---|
| D1 | Pure tree, no transposition table | §5.1, F6 |
| D3 (resolves P17) | Threefold repetition and the fifty-move rule are terminal at chess.js's thresholds; deviates from FIDE's claim rule, follows AZ17 Q9 | §5, F2, F3 |
| D6 | Root evaluated outside the budget; Σ N(root,·) = simulations = `SearchResult.nodes` | §7.1, F1, F9 |
| D9 | The contract's asynchronous `Evaluator`, batches of one, exact legal support, WDL validation, no rescaling | §8, F7 |
| D12 | Greedy tie-break by larger prior, then smaller `MoveId` | §7.4, F5, F9 |
| §14.1 | The three internal Stage 1 helpers imported by relative path | §14.1 |
| U1 | On a root with two or more legal moves, a zero-simulation abort returns the highest-prior root move (ties to the smaller `MoveId`), `stopReason: 'aborted'`, `nodes: 0`, and runs no simulation. A root with one legal move returns `'only-move'` first (U4, U9) | §9.2, §9.4, F10 a and e, F11b |
| U2 | Unvisited `RootChild.q` = `params.unvisitedValue`; the core keeps `q: null` | §9.3, F9 |
| U3 | `rootWdl` = the evaluator's root WDL | §9.3, F9 |
| U4 | One legal move: evaluate the root, no simulations, `'only-move'`, `nodes: 0` | §9.2, F11 |
| U5 | `onProgress` after each committed simulation, with a frozen payload | §9.2, D19, F10, F13 |
| U7 | The UI's existing defaults are accepted unchanged | F12 |
| U8 | `RootChild.q` is from the root side to move's perspective, documented here and in the README. Proposing the same TSDoc for `contract.ts` to its owner is optional and outside Stage 2B | §9.3, F9 |

### 18.2 Corrections applied in this revision

| # | Review correction | Sections changed |
|---|---|---|
| 1 | Reconcile I6 with I12: an independent checker may do arithmetic; production traversal may not | §1.2 (`parentVisitCount`, `valueForPlayer` rows), §10 intro, new §10.1, I5, I6, I12, I13, §14 module list, §14.1, §14.2 note, T21, §17 criterion 4 |
| 2 | Genuinely nonthrowing commit, with the trace frozen before any write | D10, §4.2 rule 4, §6.2 phases, pseudocode and notes, I10, `invariant-violation` row, F7 backup-failure and successful-commit cases, T14, §16 steps 3–4, §17 criteria 5 and 8 |
| 3 | Progress callbacks run after the commit and cannot roll it back; deterministic throw fixture | D19, §9.2, `yieldNow`/`onProgress` row of §11, new F13, T20, §17 criterion 5 |
| 4 | Zero-simulation abort; no simulation after an already-set abort; the 1 s timeout is not a bound | §1.4 cancellation row, D16, §9.2, §9.4, F10 case e and its assertions, T18, §17 criteria 5 and 9 |
| 5 | Compatibility versus activation | Review status line, §1.4 answer and new activation row, §9.6 rewritten |
| 6 | The `registry.ts` swap is deferred; Stage 2B changes no UI-owned file | §9.6, §12 last row, §14.1 `app/` row, §16 (former step 9 removed), §17 criterion 2, U6 below |
| 7 | U2, U3, U4, U5, U7 and U8 preserved | §18.1; F9 now pins `q: 0` and adds an `unvisitedValue: -0.5` cross-check; F11 pins `q: 0` and the absence of callbacks |
| 8 | Verified fixtures, derivations, citations and Stage 1 delegation preserved | F1–F8 numbers unchanged; F9–F12 numbers unchanged, with assertions added; §2 unchanged; T1–T19 unchanged except T14 and T18 |
| 9 | Acceptance criteria internally consistent and testable | §17 rewritten, with each criterion labeled T, G or R |

### 18.3 Remaining decisions

| # | Question | Specified behavior, pending confirmation | Alternative |
|---|---|---|---|
| U6 | When is the search activated in the UI? | **Deferred.** The `registry.ts` swap, and any PUCT stub engine or `models.json` entry, wait until the UI owner (Josh) agrees. They are a separate change after Stage 2B | — |
| U9 | Root with one legal move and an already-set abort: `'only-move'` or `'aborted'`? | `'only-move'`: the early return precedes the first abort check, no simulation runs either way, and the returned move is the same (F11b) | Check abort first and report `'aborted'`. This changes only the `stopReason` string, which the UI discards for stopped requests |
| — | ~~Test-only seam `src/mcts/test-seams.ts`~~ | **Resolved: removed.** The F7 backup-failure case uses `vi.mock` from the test file (§13). Invariant corruption tests call `checkTree` on hand-built trees (§10). Both approaches were confirmed to work on 2026-11-09 (§18.4) | — |

Neither U6 nor U9 blocks Stage 2B:
- U6 is outside Stage 2B by definition.
- U9 has a specified default that F11b encodes, and it is consistent with U1, U4, D16, T18 and §9.3. Choosing the alternative would change one expectation, not the design.

### 18.4 Verification of this revision (2026-11-09)

- **Cross-references.** A script outside the repository parsed this document and found no problems:
  - every `§` reference names an existing section or subsection
  - every D, U, I, T, Q and F identifier is defined
  - D1–D19, I1–I13, T1–T21, Q1–Q16 and F1–F13 (plus F11b) are numbered without gaps
  - every criterion reference names an existing criterion
  - every table row has its header's column count, and the code fences are balanced
- **Repository facts.** Every repository path named here exists. The line references `app/engine/registry.ts:5`, `app/engine/registry.ts:9` and `app/game.ts:92` resolve to the quoted lines. Earlier drafts pointed at `registry.ts:4` and `:8`, which are comment lines; this revision corrects that.
- **Fixture numbers.** A throwaway model of §6.2 and §9.2, written outside the repository, reproduced the following:
  - F5 (traces, evaluator calls and the WDL variant)
  - every F9 row, including the seed independence, `structuredClone`, the U2 cross-check and the Q-perspective case
  - F10 cases a–e, including case e's premise that its first simulation would reach a terminal leaf without an evaluator call
  - F11 and F11b
  - the last F12 row, using `PMCTS_V4_TABLE1_PUCT`
  - F13 cases a and b
  - the F7 backup-failure case, which rejects with `invalid-visit-count` after 2 evaluator calls and leaves the tree unchanged

  The model calls the repository's built Stage 0 and Stage 1 functions from `dist/`. The same model also reproduced F1 (visit order and 21 evaluator calls), F2 (traces, N(a1a8) = 44 = W, one evaluator call), F3 (roots A, A′ and B) and F4 (choices and statistics). It reproduced F6 (traces, root statistics, 7 calls) only once the helper rule for value-only entries (§8.2) was made explicit; this revision adds that rule. This model is evidence for the numbers, not a substitute for the Stage 2B tests.
- **Scope.** `git diff c7d6659 -- src app test package.json package-lock.json` is empty. The only change in the working tree is this untracked file.

### 18.5 Final readiness audit (2026-11-09)

- **Fresh artifacts.** `npm run check` passed: typecheck, a rebuild of `dist/` from the current source, and 314 of 314 tests. The §18.4 model was then rerun against the rebuilt `dist/`, and all 37 checks passed:
  - every fixture listed in §18.4
  - the F7 backup failure by injection (rejection, calls = 5, sims = 3, tree unchanged; retry trace `d2d4 d7d5 c2c4`; F5's final root statistics)
  - F6's depth-3 uniform priors, which pass `validatePriorDistribution`
  - the WDL perspective at `d2d4`: black to move, `wdl = { w: 0.25, d: 0, l: 0.75 }`, v = −0.5 for black, and W(root·d2d4) = +0.5 for white
  - the counts: Σ N(root,·) = simulations = 5, and evaluator calls = 1 + expansions = 6, all with batch size 1

  This time the model used the real `UniformEvaluator` from the rebuilt `dist/engine/`.
- **App typecheck.** `npm run typecheck:app` fails locally because `node_modules` lacks `@lichess-org/chessground` (see §17, criterion 1). This is not a code defect, but it must be cleared with `npm ci` before Stage 2B is accepted.
- **Defects corrected in this audit:**
  - **The test seam was unnecessary.** No public input can make phase 3 fail, so injection is unavoidable, but it does not need production code. A Vitest probe outside the repository showed that a partial `vi.mock` of `src/search/value.js` replaces `backupPath` for a module that imports it through `src/search/index.js`, with both `.ts` and `.js` specifiers. `test-seams.ts` is removed, and invariant corruption tests use `checkTree` on hand-built trees.
  - **I7 could not be fully checked by the checker.** The checker keeps no record of the original priors, so prior stability is now checked by the core tests.
  - **The zero-simulation abort rules were worded too broadly.** D16, T18 and U1 now apply them only to roots with two or more legal moves, which makes them consistent with U4 and U9.
  - **§14.1 now separates the core from the adapter.** The adapter uses only the core's public members and its own comparisons, and §17 criterion 4 checks this by grep.
- **Core and adapter split.** Steps 1–6 of §16, with fixtures F1–F8, need no part of `search.ts`. The adapter (step 7, F9–F13) needs only the following core members:
  - `SerialMcts.create`, `runSimulation`, `simulations` and `greedyAction`
  - `rootStatistics` (priors and visits for the zero-visit fallback and the sort; `q: null` mapped to `unvisitedValue`)
  - `rootWdl`

  No adapter rule changes core behavior.
