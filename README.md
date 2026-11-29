# Paralleela Chess Zero

CIS 565 (GPU Programming), University of Pennsylvania, final project.

Paralleela Chess Zero is a chess engine being built toward neural-network-guided, GPU-parallel Monte Carlo Tree Search. Today it runs a serial CPU search guided by an lc0 network through ONNX Runtime Web. Its design draws on AlphaZero (Silver et al., 2017) and Particle Monte Carlo Tree Search (Oren et al., arXiv:2605.08982). The project has three components:

| Component | Status |
|---|---|
| CPU PUCT search tree and correctness reference | **Stage 0 complete:** chess-rules adapter. **Stage 1 complete:** PUCT mathematical core. **Stage 2 complete:** serial chess-aware MCTS and its engine-contract adapter, used by the UI |
| Pretrained policy and value inference (ONNX Runtime Web) | **In progress:** lc0 networks (T1 256x10) through ONNX Runtime Web on WebAssembly or WebGPU, in `src/engine/lc0/` |
| GPU batched PUCT selection (Milestone 2) | **Selection only, internal:** a WGSL kernel that selects the best edge of many independent nodes of an immutable GPU-resident tree snapshot, checked against Stage 1 on an RTX 5060 and an Intel iGPU (`docs/MILESTONE2_GPU_SELECTION_SPEC.md`). Not exported through `src/index.ts`, not used by the search, not in the UI. In the AC-verified selection-only benchmark, it is faster than the Stage 1 reference CPU loop from batches of 256, but slower than a lean CPU loop at every measured batch size. No GPU expansion, backup or full search |
| PMCTS with GPU particle selection (Milestone 3 Phase B) | **Implemented, internal, hardware-tested:** `ParticleMcts` (`src/pmcts/`) implements PMCTS v4 Algorithm 2 (Oren et al.) as a float64 CPU reference. Concurrent GPU particle selection (`src/gpu/particle-select*.ts`) uses one WGSL invocation per particle, and its paths are byte-identical to the CPU reference on an RTX 5060 and an Intel iGPU through dawn.node (`docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md`, `docs/MILESTONE3_PHASE_B_REPORT.md`). Expansion, backup and chess rules stay on the CPU. **Pending:** browser integration (it is not exported through `src/index.ts` or the engine contract, and not in the UI), and evaluation with live lc0 inference. No speed or strength claim |
| Browser chess UI and diagnostics | **In progress** in `app/`: one page with the board, promotion picker and live settings, engine in a Web Worker running a model with tree search or policy only, engine info panel |

## Current scope: Stages 0–2

Stage 0 provides the chess-state foundation for the CPU search:

- An immutable `ChessState` over chess.js that keeps the move history needed for threefold repetition
- Deterministic UCI move identifiers that do not depend on any network architecture
- Explicit terminal classification
- Strict FEN validation

Stage 1 provides the pure mathematics of serial AlphaZero-style PUCT in `src/search/`:

- Validated, immutable edge statistics P, N and W, with Q = W/N derived rather than stored
- PUCT scoring `Q + C·P·√(Σ_b N)/(1 + N)`, with two separately named coefficients:
  - AlphaGo Zero's constant `c_puct`
  - The growing exploration coefficient of AlphaZero (Science 2018) and MuZero (App. B, Eq. (2)), with MuZero's constants c_init = 1.25 and c_base = 19652 and its visit total Σ_b N(s,b). It is applied to values in [−1, 1], which is a project choice. This is not PMCTS
- Deterministic argmax selection with a documented tie-break and first-visit behavior
- Alternating-sign backup driven by explicit player colors, plus exact terminal values
- Prior-distribution validation and an explicit normalization step

Stage 2 provides the serial chess-aware MCTS in `src/mcts/`, specified in `docs/STAGE2A_MCTS_SPEC.md`:

- `SerialMcts`: a search tree over Stage 1, which delegates every selection, sign and N + 1 to it
- Node identity by move history, so repetitions, including those before the root, are exact and transpositions stay separate
- Terminal positions, including threefold repetition and the fifty-move rule, scored by the rules and never by the evaluator
- Atomic simulations: a failure at any point leaves the tree unchanged
- Evaluator output validated against the contract, with the value v = w − l
- `createSerialPuctSearch()`: the engine contract's `Search`, with cancellation, progress, and a deterministic, deep-frozen `SearchResult`

**Not yet implemented:** root noise, move-temperature sampling, tree reuse, and any full GPU search. PMCTS particles are implemented internally in Milestone 3 Phase B: a CPU reference with hardware-tested concurrent GPU particle selection. Its browser integration and live-inference evaluation are pending. Milestone 2 adds only GPU batched selection on an immutable snapshot (`src/gpu/`, internal); there is no GPU expansion, backup, virtual loss or full-tree descent, and no full-search speedup is claimed. See `docs/PAPER_TRACEABILITY.md` for the source-cited mapping of every Stage 1 and Stage 2 behavior and the planned later work.

## Engine contract

`src/engine/contract.ts` defines where the UI, the search and the evaluator meet, so each part can be built in parallel:

- `Search` (CPU search): takes the game so far (`ChessStateSnapshot`), the PUCT settings and an `Evaluator`, and returns the chosen move plus per-move visits, Q and prior at the root.
- `Evaluator` (network inference): `evaluate(states)` is batched and returns, per position, priors over the legal moves only (summing to 1) and a win/draw/loss triple. An `EvaluatorFactory` builds one from a `models.json` entry and the model's bytes.
- The UI runs both inside a Web Worker.

Rules the types can't express:

- Values and WDL are from the perspective of the side to move.
- No `Math.random` in the search; use `params.seed` with `createRng` from `src/engine/rng.ts`.
- The search should check `options.signal.aborted` and call `options.yieldNow()` once per simulation, so the UI can stop it.

`src/engine/stubs.ts` provides placeholders for tests: `createRandomMover` (a `Search` that plays a random legal move) and `UniformEvaluator` (uniform priors, value 0). The UI only runs models, so it needs one downloaded first (see Models). Comments on the contract are welcome.

`createSerialPuctSearch()` from `src/mcts/` is the real CPU search. It satisfies this contract, and the Node tests check it as a drop-in for `createRandomMover`. The UI runs it with the model as its evaluator (`app/engine/searches.ts`).

## Requirements

- Node.js `^22.12.0 || ^24.0.0 || >=26.0.0`, enforced by `engine-strict`. Developed on Node 22.20.0 with npm 10.9.3.

## Installation

Use `npm ci` so the exact versions in `package-lock.json` are installed:

```sh
npm ci
```

## Models

Download T1 256x10 distilled from [lczero.org's best networks page](https://lczero.org/play/networks/bestnets/) and convert it with lc0's `leela2onnx` (developed with lc0 0.32.1):

```sh
brew install lc0
curl -LO https://storage.lczero.org/files/networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz
mkdir -p app/public/models
lc0 leela2onnx --input=t1-256x10-distilled-swa-2432500.pb.gz --output=app/public/models/t1-256x10.onnx
```

To add another network, run `lc0 describenet --weights=<file>.pb.gz` first. Only `Input: INPUT_CLASSICAL_112_PLANE` networks are supported. Then convert it the same way and add an entry to `models.json` with its `bytes`, `sha256` and `"options": { "inputFormat": "classical-112" }`.

## Commands

| Command | Purpose |
|---|---|
| `npm test` | Run the full Vitest suite once (about 40 s, mostly perft) |
| `npm run test:watch` | Run Vitest in watch mode |
| `npm run test:gpu` | Real-WebGPU correctness suite (Milestone 2), once per hardware adapter via dawn.node; see `docs/MILESTONE2_GPU_SELECTION_SPEC.md` §8 |
| `npm run bench:gpu-select` | Selection-only CPU vs GPU microbenchmark, once per hardware adapter (§15 of the same document); `-- --out <file>` saves the JSON report |
| `npm run typecheck` | Strict type-check of `src` (no DOM, library types checked), then of `src` and `test` |
| `npm run build` | Emit ESM JavaScript and `.d.ts` files to `dist/` |
| `npm run check` | Type-check, build and test |
| `npx vitest run --exclude test/chess/perft.test.ts` | Fast inner loop that skips perft (under 1 s) |
| `npm run dev` | Start the UI at http://localhost:5173 |
| `npm run build:app` | Build the UI into `dist-app/` |
| `npm run typecheck:app` | Type-check the UI in `app/` (with DOM types) |
| `npm run fetch-models` | Download each model in `app/public/models.json` from its `source` URL into `app/public/models/` (gitignored) and check its sha256 |

## Directory structure

```
src/
  index.ts              package entry point (re-exports the chess, search and engine layers)
  chess/
    types.ts            Color, PieceType, PromotionPiece, Square and runtime guards
    move.ts             MoveId (UCI), MoveSpec, LegalMove, parsing and ordering
    state.ts            ChessState, GameStatus, snapshots, FEN validation
    errors.ts           ChessAdapterError and its codes
    index.ts            public surface of the chess layer
  search/
    edge.ts             EdgeStats invariants, initialization, Q = W/N, single-edge backup
    exploration.ts      constant c_puct and the AlphaZero/MuZero growing coefficient
    select.ts           PUCT scores, parent visit total, deterministic selection
    value.ts            value perspective, terminal values, alternating-sign path backup
    priors.ts           prior validation and explicit normalization
    errors.ts           SearchError and its codes
    index.ts            public surface of the search mathematics
  mcts/
    serial.ts           SerialMcts: the tree, four-phase atomic simulation, root reports
    node.ts             internal nodes, expansion, frozen copies for the checker
    evaluation.ts       evaluator-output validation and v = w − l
    report.ts           root statistics, visit distribution, greedy move, describe()
    search.ts           createSerialPuctSearch, the engine contract adapter
    invariants.ts       independent tree-invariant checker
    errors.ts           MctsError and its codes
    index.ts            public surface of the MCTS
  gpu/                  Milestone 2, internal (not exported through index.ts; the build emits dist/gpu/, which permits deep imports): snapshot serializer, move keys, tables, WGSL kernel, upload and dispatch
  engine/
    contract.ts         interfaces shared by the UI, the search and the evaluator
    rng.ts              seeded counter-based random numbers
    stubs.ts            placeholder search and evaluator
    lc0/                lc0 evaluator: 112-plane input encoding, policy mapping, ONNX network wrapper
app/                    browser UI (Vite): single game page with live settings, game controller, Web Worker engine host
test/
  chess/                Vitest suites (perft, special moves, terminal states, isolation, moves)
  search/               Vitest suites with hand-derived PUCT, backup and prior fixtures
  engine/               Vitest suites for the stubs, the RNG and the lc0 evaluator (reference outputs need the model in app/public/models)
  mcts/                 Vitest suites for the MCTS fixtures F1–F13, failures, invariants and the adapter
  fixtures/             perft positions with cited reference counts, and MCTS fixture positions and scripts
  helpers/              test-only perft, assertion, search-fixture, GPU-tree and CPU/GPU equivalence helpers
  gpu-cpu/              CPU-only tests of src/gpu (part of npm test)
  gpu/                  real-WebGPU correctness suite (*.gpu-test.ts; npm run test:gpu only)
  gpu-bench/            selection microbenchmark (*.gpu-bench.ts; npm run bench:gpu-select only)
docs/
  CHESS_ADAPTER.md      adapter design, chess.js semantics, limitations
  PAPER_TRACEABILITY.md requirement → source → code → test table
  STAGE2A_MCTS_SPEC.md  serial MCTS and adapter specification, fixtures and acceptance criteria
  MILESTONE2_GPU_SELECTION_SPEC.md  GPU batched selection: layout, kernel, error bound, correctness and benchmark results
  benchmarks/           raw JSON benchmark reports
```

The lc0 evaluator is in `src/engine/lc0/`. Keeping chess rules, search and evaluation in separate modules lets each one be replaced on its own, for example by a GPU rules kernel or an ONNX evaluator.

## Dependencies

All versions are pinned exactly: `save-exact=true` in `.npmrc` and lockfile v3.

| Package | Version | Role |
|---|---|---|
| chess.js | 1.4.0 | Runtime: legal moves and game-state predicates |
| @lichess-org/chessground | 10.5.0 | Runtime: the UI's board. GPL-3.0-or-later, so the built UI is GPL-3.0 |
| onnxruntime-web | 1.31.1 | Runtime: runs the lc0 network in the UI on WebAssembly or WebGPU |
| onnxruntime-node | 1.31.1 | Development: runs the lc0 network in the reference-output tests |
| typescript | 7.0.2 | Development: type-checking and build |
| vitest | 4.1.12 | Development: test runner |
| webgpu | 0.6.2 | Development: Dawn's Node binding (dawn.node), used only by the GPU test and benchmark runs |
| vite | 7.3.7 | Development: Vitest's bundler and the UI dev server, pinned through `overrides` |

**Why Vitest 4.1.12 and an explicit vite override.**
- Vitest 5.0.5 and vite 8.x both pull in optional peer chains (`@vitest/browser-*` and `@vitejs/devtools`) that resolve to the newer Vitest 5.1.0.
- npm 10.9.3 crashes on that conflict with `Cannot read properties of null (reading 'edgesOut')`.
- Pinning vite 7.3.7 through `overrides` gives a single deduplicated vite and keeps peer-dependency checking on. `--legacy-peer-deps` would have disabled that checking.
- Vitest 4.1.12 is a maintained release published the same day as 5.0.5.

## Known limitations

These are detailed in `docs/CHESS_ADAPTER.md`:

- **Draws are not claimed.** chess.js ends the game on threefold repetition and the fifty-move rule without a claim, but FIDE (2023) Articles 9.2 and 9.3 require one. The Stage 2 search treats them as terminal, following AlphaZero (decision D3 in `docs/STAGE2A_MCTS_SPEC.md`).
- **Dead positions are partly detected.** Only chess.js's insufficient-material patterns are recognized, which is a subset of FIDE Article 5.2.2 dead positions.
- **Rare repetition under-count.** chess.js can under-count repetitions after a double pawn push next to an enemy pawn that cannot legally capture en passant. This is untested.
- **FEN loses earlier history.** A state built from a FEN knows nothing about positions before that FEN. Game history must be passed with `ChessState.fromSnapshot`.
- **`play()` replays the whole history.** chess.js has no clone, so each `play()` costs O(game length). This is acceptable for the reference implementation; a faster path would need to be validated against it.

## Integration direction

- **Evaluator (Neural Network Inference).** Not implemented yet, and no inference dependencies are installed.
  - The search consumes the asynchronous, batched `Evaluator` interface in `src/engine/contract.ts`.
  - `LegalMove`/`MoveSpec` carry everything a policy-index mapping needs.
  - The mapping itself, input planes and board orientation will be defined only after the model is verified. Outputs follow the contract's side-to-move perspective.
- **UI (Browser UI).** In progress in `app/`; see "Engine contract" above.
  - `ChessState.fromSnapshot({ startFen, moves })` is the entry point that preserves history.
  - `describe()` and `snapshot()` return plain JSON-safe data, suitable for a Web Worker boundary.
  - Moves use UCI identifiers, with SAN available for display.
