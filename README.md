# Paralleela Chess Zero

CIS 565 (GPU Programming), University of Pennsylvania, final project.

A chess engine that runs in the browser: an lc0 network guides Monte Carlo Tree Search, with the network and, for PMCTS, the whole search on the GPU through WebGPU. It follows AlphaZero (Silver et al., 2017) and Particle Monte Carlo Tree Search (Oren et al., arXiv:2605.08982).

## Quick start

Needs Node.js `^22.12.0 || ^24.0.0 || >=26.0.0`. Download T1 256x10 distilled from [lczero.org](https://lczero.org/play/networks/bestnets/) and convert it with lc0's `leela2onnx` (developed with lc0 0.32.1):

```sh
npm ci
brew install lc0
curl -LO https://storage.lczero.org/files/networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz
mkdir -p app/public/models
lc0 leela2onnx --input=t1-256x10-distilled-swa-2432500.pb.gz --output=app/public/models/t1-256x10.onnx
npm run dev
```

Then open http://localhost:5173 and pick a game. Another chess network needs `Input: INPUT_CLASSICAL_112_PLANE` (check with `lc0 describenet`) and an entry in `app/public/models.json` with its `bytes` and `sha256`.

Connect 4 plays with our own self-play network: download `connect4.onnx` from the [Model weights release](https://github.com/Josh0323/Paralleela-Chess-Zero/releases/tag/models-v1) into `app/public/models/`. A newly trained one also needs its `bytes` and `sha256` in the `"game": "connect4"` entry of `models.json`, and the release's copy replaced, since the site's deploy downloads it from there.

## Search modes

| Mode | What it does |
|---|---|
| MCTS | PUCT tree search. Batch size 1 is serial, one network call per simulation; a larger batch sends up to that many leaves per network call, with virtual loss |
| PMCTS | PMCTS v4: 16 particles per iteration sample from an improved policy, with importance weights. Every step runs on the GPU when the network does (chess's custom WebGPU kernels, or ONNX Runtime's WebGPU backend for Connect 4); otherwise it runs on the CPU |

Each move stops at the node cap or the time limit, whichever comes first. "Network runs on" picks the device for the network: the CPU runs ONNX Runtime on WebAssembly; the GPU runs our WGSL lc0 network, falling back to ONNX Runtime's WebGPU backend, then to the CPU.

## Architecture

```
src/
  chess/          ChessState: mailbox move generator, FEN, game status and history (chess.js only validates FENs and writes SAN)
  connect4/       Connect4State, and Connect4Evaluator for the self-play network
  engine/         contract.ts (Search, Evaluator), search.ts (the search loop every mode shares), evaluator checks, seeded RNG
  engine/lc0/     lc0 input encoding, policy mapping, ONNX Runtime network, Lc0Evaluator
  puct/           the PUCT tree; batch size 1 is serial PUCT
  pmcts/          ParticleMcts: PMCTS v4 on the CPU in float64, the reference for the GPU version
  gpu/            device helpers; chess/ WGSL chess rules and lc0 encoder; connect4/ WGSL Connect 4; lc0/ the WebGPU lc0 network; pmcts/ PMCTS on the GPU for either game
app/              browser UI (Vite): game picker, one page shared by both games (chess.ts and connect4.ts hold the boards), the engine in a Web Worker
test/             Vitest suites; test/gpu/*.gpu-test.ts run on real WebGPU through dawn.node
scripts/          run-gpu-tests, generate-lc0-reference
docs/benchmarks/  raw benchmark reports and figures from milestones 2 and 3
```

The engine contract keeps the UI, the searches and the evaluator apart: a `Search` takes the game so far, the search parameters and an `Evaluator`, and returns the move with per-move visits, Q and prior at the root. Values are always from the side to move.

## Commands

| Command | Purpose |
|---|---|
| `npm test` | Unit tests (about 11 s); the lc0 reference checks skip without the model |
| `npm run test:gpu` | WebGPU tests, once per hardware adapter through dawn.node; needs the model |
| `npm run typecheck` | Strict type-check of `src`, then `src` and `test` |
| `npm run check` | Type-check and unit tests |
| `npm run dev` / `npm run build:app` / `npm run preview` | UI dev server, production build into `dist-app/`, and preview of that build |
| `npm run typecheck:app` | Type-check the UI |

`test/search.test.ts` snapshots every search's root statistics on fixed positions, so a refactor that changes search behaviour fails there.

## Known limitations

- Threefold repetition and the fifty-move rule end the game without a claim, as in AlphaZero; FIDE Articles 9.2 and 9.3 require one.
- Dead positions are detected only through insufficient material.
- After a double pawn push next to an enemy pawn that cannot legally capture en passant, repetitions can be under-counted, as in chess.js.
- A position loaded from FEN has no earlier history; pass the game with `ChessState.fromSnapshot` to keep repetitions.
- PMCTS reports no W/D/L and rounds the node budget up to a multiple of 16.
- No root noise, move-temperature sampling or tree reuse.

The milestone specs, reports and benchmark harnesses were removed in the refactor; they remain in the history at commit `2ba2975`.

## License

`@lichess-org/chessground` is GPL-3.0-or-later and the lc0 policy table (`src/engine/lc0/policy-table.ts`) is copied from lc0 (GPL-3.0), so the built UI is GPL-3.0.
