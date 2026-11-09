# Paralleela Chess Zero

CIS 565 (GPU Programming), University of Pennsylvania, final project.

Paralleela Chess Zero is a neural-network-guided chess engine built around GPU-parallel Monte Carlo Tree Search. Its design draws on AlphaZero (Silver et al., 2017) and Particle Monte Carlo Tree Search (Oren et al., arXiv:2605.08982). The project has three components:

| Component | Status |
|---|---|
| CPU PUCT search tree and correctness reference | **Stage 0 complete:** chess-rules adapter. **Stage 1 complete:** PUCT mathematical core. The search tree is not started |
| Pretrained policy and value inference (ONNX Runtime Web) | Not started in this repository |
| Browser chess UI and diagnostics | Not started in this repository |

## Current scope: Stages 0 and 1

Stage 0 provides the chess-state foundation for the CPU search:

- An immutable `ChessState` over chess.js that keeps the move history needed for threefold repetition
- Deterministic UCI move identifiers that do not depend on any network architecture
- Explicit terminal classification
- Strict FEN validation

Stage 1 provides the pure mathematics of serial AlphaZero-style PUCT in `src/search/`:

- Validated, immutable edge statistics P, N and W, with Q = W/N derived rather than stored
- PUCT scoring `Q + C·P·√(Σ_b N)/(1 + N)`, with two separately named coefficients:
  - AlphaGo Zero's constant `c_puct`
  - The PMCTS v4 Eq. (40) dynamic schedule, evaluated with AlphaGo Zero's visit total; this is not a reproduction of PMCTS
- Deterministic argmax selection with a documented tie-break and first-visit behavior
- Alternating-sign backup driven by explicit player colors, plus exact terminal values
- Prior-distribution validation and an explicit normalization step

**Not yet implemented:** the search tree and traversal loop, any evaluator, neural inference, root noise, temperature, PMCTS particles, GPU code and UI. See `docs/PAPER_TRACEABILITY.md` for the source-cited mapping of every Stage 1 function and the planned Stage 2+ work.

## Requirements

- Node.js `^22.12.0 || ^24.0.0 || >=26.0.0`, enforced by `engine-strict`. Developed on Node 22.20.0 with npm 10.9.3.

## Installation

Use `npm ci` so the exact versions in `package-lock.json` are installed:

```sh
npm ci
```

## Commands

| Command | Purpose |
|---|---|
| `npm test` | Run the full Vitest suite once (about 40 s, mostly perft) |
| `npm run test:watch` | Run Vitest in watch mode |
| `npm run typecheck` | Strict type-check of `src` (no DOM, library types checked), then of `src` and `test` |
| `npm run build` | Emit ESM JavaScript and `.d.ts` files to `dist/` |
| `npm run check` | Type-check, build and test |
| `npx vitest run --exclude test/chess/perft.test.ts` | Fast inner loop that skips perft (under 1 s) |

## Directory structure

```
src/
  index.ts              package entry point (re-exports the chess and search layers)
  chess/
    types.ts            Color, PieceType, PromotionPiece, Square and runtime guards
    move.ts             MoveId (UCI), MoveSpec, LegalMove, parsing and ordering
    state.ts            ChessState, GameStatus, snapshots, FEN validation
    errors.ts           ChessAdapterError and its codes
    index.ts            public surface of the chess layer
  search/
    edge.ts             EdgeStats invariants, initialization, Q = W/N, single-edge backup
    exploration.ts      constant c_puct and PMCTS v4 dynamic coefficient
    select.ts           PUCT scores, parent visit total, deterministic selection
    value.ts            value perspective, terminal values, alternating-sign path backup
    priors.ts           prior validation and explicit normalization
    errors.ts           SearchError and its codes
    index.ts            public surface of the search mathematics
test/
  chess/                Vitest suites (perft, special moves, terminal states, isolation, moves)
  search/               Vitest suites with hand-derived PUCT, backup and prior fixtures
  fixtures/             perft positions with cited reference counts
  helpers/              test-only perft, assertion and search-fixture helpers
docs/
  CHESS_ADAPTER.md      adapter design, chess.js semantics, limitations
  PAPER_TRACEABILITY.md requirement → source → code → test table
```

The search tree and evaluator modules will be added under `src/` in later stages. Keeping chess rules, search and evaluation in separate modules lets each one be replaced on its own, for example by a GPU rules kernel or an ONNX evaluator.

## Dependencies

All versions are pinned exactly: `save-exact=true` in `.npmrc` and lockfile v3.

| Package | Version | Role |
|---|---|---|
| chess.js | 1.4.0 | Runtime: legal moves and game-state predicates |
| typescript | 7.0.2 | Development: type-checking and build |
| vitest | 4.1.12 | Development: test runner |
| vite | 7.3.7 | Development: Vitest's bundler, pinned through `overrides` |

**Why Vitest 4.1.12 and an explicit vite override.**
- Vitest 5.0.5 and vite 8.x both pull in optional peer chains (`@vitest/browser-*` and `@vitejs/devtools`) that resolve to the newer Vitest 5.1.0.
- npm 10.9.3 crashes on that conflict with `Cannot read properties of null (reading 'edgesOut')`.
- Pinning vite 7.3.7 through `overrides` gives a single deduplicated vite and keeps peer-dependency checking on. `--legacy-peer-deps` would have disabled that checking.
- Vitest 4.1.12 is a maintained release published the same day as 5.0.5.

## Known limitations

These are detailed in `docs/CHESS_ADAPTER.md`:

- **Draws are not claimed.** chess.js ends the game on threefold repetition and the fifty-move rule without a claim, but FIDE (2023) Articles 9.2 and 9.3 require one. Whether the search treats these as terminal is an open Stage 2 decision.
- **Dead positions are partly detected.** Only chess.js's insufficient-material patterns are recognized, which is a subset of FIDE Article 5.2.2 dead positions.
- **Rare repetition under-count.** chess.js can under-count repetitions after a double pawn push next to an enemy pawn that cannot legally capture en passant. This is untested.
- **FEN loses earlier history.** A state built from a FEN knows nothing about positions before that FEN. Game history must be passed with `ChessState.fromSnapshot`.
- **`play()` replays the whole history.** chess.js has no clone, so each `play()` costs O(game length). This is acceptable for the reference implementation; a faster path would need to be validated against it.

## Integration direction

The following are not implemented, and no dependencies for them are installed.

- **Evaluator (Neural Network Inference).**
  - The search will consume an asynchronous, batched evaluator interface.
  - `LegalMove`/`MoveSpec` carry everything a policy-index mapping needs.
  - The mapping itself, input planes, board orientation and value perspective will be defined only after the model is verified.
- **UI (Browser UI).**
  - `ChessState.fromSnapshot({ startFen, moves })` is the entry point that preserves history.
  - `describe()` and `snapshot()` return plain JSON-safe data, suitable for a Web Worker boundary.
  - Moves use UCI identifiers, with SAN available for display.
