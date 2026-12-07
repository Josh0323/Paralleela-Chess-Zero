# Paralleela Chess Zero

Paralleela Chess Zero brings Leela Chess Zero (lc0), the open-source engine based on Google Deepmind's reinforcement learning models such as AlphaGo and AlphaZero, to the browser. An lc0 network guides Monte Carlo Tree Search, and WebGPU runs the network on the player's own GPU. With Particle Monte Carlo Tree Search the whole search runs on the GPU.

Gordon Kim, Josh Kim, Ethan Yang

**Try it yourself!** https://euikwang.com/Paralleela-Chess-Zero/



https://github.com/user-attachments/assets/83661a13-0559-4d84-a32c-26c4f97868f6



## Background

### AlphaZero and Leela Chess Zero

AlphaZero replaces a handcrafted evaluation function with a neural network trained by self-play. Given a position, the network returns a *policy*, a prior probability for each move, and a *value*, the expected result. The search uses the policy to choose which moves to explore and the value to score positions it stops at. Leela Chess Zero (lc0) is the open-source chess version; we use its published networks and did not train them ourselves.

### Monte Carlo Tree Search

MCTS grows a game tree one simulation at a time. Each simulation walks from the root to a leaf, at every node picking the child with the best PUCT score, which trades off the child's average value against its prior and how often it has been visited. The network evaluates the leaf, and its value is backed up along the path. When the budget runs out, the most-visited root move is played.

PUCT is hard to parallelize because each simulation depends on the statistics left by the previous one. Sending several leaves to the network at once needs *virtual loss*, a temporary penalty on paths still being evaluated so other walks avoid them, and that changes what the search explores.

### Particle Monte Carlo Tree Search

PMCTS replaces the sequential walk with many independent *particles*. Each iteration, the particles sample paths from an improved policy, and importance weights correct for that sampling. Since no particle waits on another, one iteration is many independent walks that map naturally onto GPU threads.

### The network

lc0's networks are transformers that treat the board as 64 tokens, one per square. The input is 112 planes of 8×8: the last eight positions plus castling rights, side to move and the fifty-move counter. An embedding projects each square to a vector, then a stack of encoder blocks runs self-attention between squares followed by a feed-forward layer, each with a residual connection and layer norm. lc0's *smolgen* adds a position-dependent bias to the attention scores. Three heads read the result: policy over 1858 possible moves, value as win/draw/loss, and moves left. A name such as 768x15x24h means 768-wide embeddings, 15 encoder blocks and 24 attention heads.

Almost all the work is matrix multiplication on a (batch × 64 squares) × width activation, plus attention, softmax and layer norm, so these are what our WGSL kernels implement. Weights are 81 to 410 MB, so they are uploaded once and stay on the GPU, in f16 when the GPU supports `shader-f16` and in f32 otherwise.

## Features

### Search modes

| Mode | What it does |
|---|---|
| MCTS | PUCT tree search. Batch size 1 is serial, one network call per simulation; a larger batch sends up to that many leaves per network call, with virtual loss |
| PMCTS | PMCTS v4: 16 particles per iteration sample from an improved policy, with importance weights. Every step runs on the GPU when the network does; otherwise it runs on the CPU |

Each move stops at the node cap or the time limit, whichever comes first.

### Networks and backends

| Network | Size |
|---|---|
| T1 256x10 distilled | 81 MB |
| T3 512x15x16h distilled | 342 MB |
| T82 768x15x24h | 379 MB |
| BT3 768x15x24h | 410 MB |

"Network runs on" picks the device for the network: the CPU runs ONNX Runtime on WebAssembly; the GPU runs our WGSL lc0 network, falling back to ONNX Runtime's WebGPU backend, then to the CPU.

> **TODO:** list UI features (PGN/FEN import and export, per-move visits/Q/prior, game report).

## Puzzles to try

Paste a FEN into the FEN box in the [live demo](https://euikwang.com/Paralleela-Chess-Zero/) and let the engine move. Try the same puzzle with different networks, search modes and time limits to see which configurations find the answer.

| # | FEN | What to look for |
|---|---|---|
| 1 | `r3r1kb/5p1p/2p1qPp1/1p1n2R1/6N1/2P2N2/pP3KPQ/2R5 w - - 0 1` | <details><summary>Solution</summary>Rxg6</details> |
| 2 | `2krr3/1p5p/p4p2/2B3p1/PP2q3/6Q1/2R2PPP/4R2K w - - 2 2` | The smallest network (T1 256x10) does not find it; try a larger one. <details><summary>Solution</summary>Qg4+</details> |

## Architecture

> **TODO (figure):** block diagram: UI (main thread) ↔ Web Worker ↔ Search (MCTS / PMCTS) ↔ Evaluator ↔ {WGSL lc0 kernels | ONNX Runtime WebGPU | ONNX Runtime WASM}. Mark which boxes live on the GPU. Suggested path: `docs/figures/architecture.svg`.

The engine contract keeps the UI, the searches and the evaluator apart: a `Search` takes the game so far, the search parameters and an `Evaluator`, and returns the move with per-move visits, Q and prior at the root. Values are always from the side to move. This is what lets any search run against any backend.

```
src/
  chess/          ChessState: mailbox move generator, FEN, game status and history
  engine/         the Search and Evaluator contract, the search loop every mode shares
  engine/lc0/     lc0 input encoding, policy mapping, ONNX Runtime network
  puct/           the PUCT tree; batch size 1 is serial PUCT
  pmcts/          PMCTS on the CPU in float64, the reference for the GPU version
  gpu/            WGSL chess rules and lc0 encoder, the WebGPU lc0 network, PMCTS on the GPU
app/              browser UI (Vite); the engine runs in a Web Worker
test/             Vitest suites; test/gpu/ runs on real WebGPU through dawn.node
docs/benchmarks/  benchmark reports and figures
```

## GPU implementation

### lc0 network in WGSL

> **TODO (in progress, compute shader rewrite):** how the network runs as WGSL compute shaders: precision (f16 weights, accumulation), how a batch is laid out, which layers are fused, and what we learned tuning it. High level only, with no kernel listings.

> **TODO (figure):** one transformer block as a sequence of dispatches.

### Chess rules and input encoding on the GPU

> **TODO:** move generation and lc0's 112-plane input encoding written in WGSL, so that positions never go back to the CPU between search and evaluation. Mention GPU perft as the correctness check.

### PMCTS on the GPU

> **TODO:** one PMCTS iteration step by step (sample particles → encode → evaluate → importance weights → backup), which parts are parallel, and why keeping the whole loop on the GPU avoids CPU↔GPU round trips.

> **TODO (figure):** a diagram of one PMCTS iteration showing particles, dispatches and buffers.

## Correctness and testing

> **TODO:** short summary:
> - The float64 CPU PMCTS is the reference the GPU version is checked against.
> - lc0 outputs are checked against reference positions within lc0's cross-backend tolerance.
> - GPU perft checks the WGSL move generator.
> - `test/search.test.ts` snapshots every search's root statistics on fixed positions, so a change in search behaviour fails there.
> - GPU tests run on real WebGPU through dawn.node.

## Performance

### Test hardware

| Machine | CPU | GPU | OS | Browser / runtime |
|---|---|---|---|---|
| TODO | | | | |

### Methodology

> **TODO:** how each number was measured: warmup and timed runs, medians and spread, power source, what each timing includes (upload, dispatch, readback) and excludes (model load, session creation), and how correctness was checked during the benchmark.

### Inference throughput by batch size

Positions per second for one network call, by backend and batch size.

> **TODO (figure):** line chart of positions/s against batch size (log x axis: 1, 2, 4, …, 256) with one line per backend: ONNX Runtime CPU (WASM), ONNX Runtime WebGPU, our WGSL kernels. One panel per network. Suggested path: `docs/figures/inference-throughput.png`.

| Network | Batch | ORT CPU (pos/s) | ORT WebGPU (pos/s) | WGSL kernels (pos/s) |
|---|---|---|---|---|
| T1 256x10 | 1 | TODO | TODO | TODO |
| T1 256x10 | 16 | TODO | TODO | TODO |
| T1 256x10 | 64 | TODO | TODO | TODO |
| T3 512x15 | … | | | |
| T82 768x15 | … | | | |
| BT3 768x15 | … | | | |

> **TODO (figure):** latency per call (ms) against batch size, to show where each backend stops scaling.

### Search throughput

Nodes per second inside a real search, by search mode, batch size and backend.

> **TODO (figure):** grouped bar chart of nodes/s: serial MCTS, batched MCTS (batch 4/16/32/64), PMCTS on CPU, PMCTS on GPU, each on ORT CPU / ORT WebGPU / WGSL kernels. Suggested path: `docs/figures/search-throughput.png`.

| Search | Batch | Backend | Network | Nodes/s | Speedup over serial MCTS on ORT CPU |
|---|---|---|---|---|---|
| MCTS | 1 | ORT CPU | T1 | TODO | 1.0× |
| MCTS | 16 | WGSL kernels | T1 | TODO | TODO |
| PMCTS | 16 particles | CPU tree, ORT CPU | T1 | TODO | TODO |
| PMCTS | 16 particles | GPU | T1 | TODO | TODO |

### PMCTS breakdown

> **TODO (figure):** stacked bar of time per PMCTS iteration by phase (selection/sampling, encoding, network, backup, readback), on the CPU against the GPU.

> **TODO:** what dominates, and how much moving the search onto the GPU saves over the network alone.

### Tournament

Every model and engine configuration plays every other in a round robin.

> **TODO:** match conditions: time control (or fixed nodes), number of games per pairing, opening book or random openings, colour alternation, adjudication rules (resignation, draw), and the machine the tournament ran on.

**Participants**

| ID | Network | Search | Batch | Backend |
|---|---|---|---|---|
| TODO | T1 256x10 | MCTS | 1 | ORT CPU |
| TODO | T1 256x10 | MCTS | 32 | WGSL kernels |
| TODO | T1 256x10 | PMCTS | — | GPU |
| TODO | … | | | |

**Crosstable**

> **TODO:** score of the row engine against the column engine (W–L–D).

| | A | B | C | … |
|---|---|---|---|---|
| A | — | | | |
| B | | — | | |
| C | | | — | |

**Ratings**

> **TODO (figure):** Elo of each configuration relative to a baseline (serial MCTS on ORT CPU with T1 = 0), with error bars. Suggested path: `docs/figures/tournament-elo.png`.

| Rank | Configuration | Games | Score | Elo (± 95%) | Mean nodes/move |
|---|---|---|---|---|---|
| 1 | TODO | | | | |

> **TODO (figure):** Elo against mean nodes/move, to show whether strength follows search throughput, and where a bigger network beats a faster one.

### Analysis

> **TODO:** discussion of the results:
> - where GPU inference overtakes the CPU, and why batch 1 does not benefit
> - batched MCTS against PMCTS: throughput against search quality (virtual loss)
> - bigger network against more nodes at a fixed time
> - browser-specific costs: WebGPU dispatch overhead, readback, the WASM thread count

### Lessons and negative results

> **TODO:** things that did not work, or that surprised us. Candidates:
> - Turning off ONNX Runtime WebGPU graph optimization made it slower, not faster, so op fusion is not why ORT WebGPU loses to its CPU backend.
> - The DirectML batch-order artifact: a session is fast only for the first batch size it runs (`docs/benchmarks/README.md`).
> - GPU PUCT selection alone lost to a lean CPU baseline at every batch size, which pushed us toward running the whole PMCTS loop on the GPU.

Earlier milestone benchmark reports (Node ONNX Runtime across CPU, DirectML and WebGPU, and GPU PUCT selection) are in [`docs/benchmarks/`](docs/benchmarks/README.md).

## Known limitations

- Threefold repetition and the fifty-move rule end the game without a claim, as in AlphaZero; FIDE Articles 9.2 and 9.3 require one.
- Dead positions are detected only through insufficient material.
- After a double pawn push next to an enemy pawn that cannot legally capture en passant, repetitions can be under-counted, as in chess.js.
- A position loaded from FEN has no earlier history; pass the game with `ChessState.fromSnapshot` to keep repetitions.
- PMCTS reports no W/D/L and rounds the node budget up to a multiple of 16.
- No root noise, move-temperature sampling or tree reuse.
- lc0 networks with a 64-dimensional attention head depth are not supported.
- Needs a browser with WebGPU for the GPU paths. TODO: list the browsers we tested.

## Future work

> **TODO:** for example tree reuse between moves, W/D/L for PMCTS, root noise and temperature for varied play, and more network formats.

## References

- D. Silver et al., "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm," 2017.
- Oren et al., "Particle Monte Carlo Tree Search," arXiv:2605.08982.
- [Leela Chess Zero](https://lczero.org/) and its networks.
- [ONNX Runtime Web](https://onnxruntime.ai/), [chessground](https://github.com/lichess-org/chessground), [chess.js](https://github.com/jhlywa/chess.js).

## License

`@lichess-org/chessground` is GPL-3.0-or-later and the lc0 policy table (`src/engine/lc0/policy-table.ts`) is copied from lc0 (GPL-3.0), so the built UI is GPL-3.0.
