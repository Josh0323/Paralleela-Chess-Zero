# Paralleela Chess Zero

* Gordon Kim: 
* Josh Kim: 
* Ethan Yang: 

Paralleela Chess Zero brings Leela Chess Zero (lc0) to the browser. lc0 is an open-source chess engine modeled on DeepMind's AlphaZero. An lc0 network guides Monte Carlo Tree Search, and WebGPU runs the network on the player's own GPU. With Particle Monte Carlo Tree Search the whole search runs on the GPU.

**Try it yourself!** https://euikwang.com/Paralleela-Chess-Zero/


https://github.com/user-attachments/assets/83661a13-0559-4d84-a32c-26c4f97868f6

<details>
<summary><b>For fun: Puzzles!</b></summary>

Paste a FEN into the FEN box in the [live demo](https://euikwang.com/Paralleela-Chess-Zero/) and let the engine move. Try the same puzzle with different networks, search modes and time limits to see which configurations find the answer.

> **Note:** PMCTS samples at random, so it sometimes stumbles onto a move the network rates poorly. A weak network can rate the winning move so low that it never finds it, however long it runs (puzzle 2 with T1 256x10).

| # | FEN | Solution |
|---|---|---|
| 1 | `r3r1kb/5p1p/2p1qPp1/1p1n2R1/6N1/2P2N2/pP3KPQ/2R5 w - - 0 1` | Rxg6 |
| 2 | `2krr3/1p5p/p4p2/2B3p1/PP2q3/6Q1/2R2PPP/4R2K w - - 2 2` | Qg4+ |

</details>


## Features

Each side has its own engine settings and a configurable time limit per move. The network, tree implementation, and the backend together set how strong the moves are and how fast the search runs.

### Monte Carlo Tree

| Tree | Search | Description |
|---|---|---|
| CPU | MCTS | Builds a tree of moves one walk at a time. Each walk follows the most promising moves by the Predictor + Upper Confidence bounds applied to Trees (PUCT) formula, has the network evaluate where it ends, and updates scores on the way back. |
| GPU | PMCTS | Sends out many independent walks, called *particles*, at once. The tree, chess rules and network all stay on the GPU, so the CPU only reads back the final move. |

### Network Inference Backend

Backend picks what runs the network under a CPU tree:

| Backend | Runs on |
|---|---|
| ONNX Runtime CPU | ONNX Runtime on WebAssembly |
| ONNX Runtime GPU | ONNX Runtime's WebGPU backend |
| Kernels | our WGSL lc0 network |

#### The network

lc0's networks are transformers that treat the board as 64 tokens, one per square. The input is 112 planes of 8×8: the last eight positions plus castling rights, side to move and the fifty-move counter. An embedding projects each square to a vector, then a stack of encoder blocks runs self-attention between squares followed by a feed-forward layer, each with a residual connection and layer norm. lc0's *smolgen* adds a position-dependent bias to the attention scores. Three heads read the result: policy over 1858 possible moves, value as win/draw/loss, and moves left. A name such as 768x15x24h means 768-wide embeddings, 15 encoder blocks and 24 attention heads.

Almost all the work is matrix multiplication on a (batch × 64 squares) × width activation, plus attention, softmax and layer norm, so these are what our WGSL kernels implement. Weights are 81 to 410 MB, so they are uploaded once and stay on the GPU, in f16 when the GPU supports `shader-f16` and in f32 otherwise.

### Leela Chess Zero Engine

AlphaZero replaces a handcrafted evaluation engine such as StockFish with a neural network trained by self-play. Given a position, the network returns a *policy*, a prior probability for each move, and a *value*, the expected result. The search uses the policy to choose which moves to explore and the value to score positions it stops at. Leela Chess Zero (lc0) is the open-source chess version; we use its published networks and did not train them ourselves.

| Network | Size |
|---|---|
| T1 256x10 distilled | 81 MB |
| T3 512x15x16h distilled | 342 MB |
| T82 768x15x24h | 379 MB |
| BT3 768x15x24h | 410 MB |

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

## Performance Analysis

> **Note on ORT CPU (WASM):** The ORT CPU backend may not run as expected on the deployed GitHub Pages site, which causes it be extremely slow. Run it from a local build to reproduce numbers shown here. ORT CPU is included only as a baseline; the comparison that matters is ORT GPU (WebGPU) against our custom WebGPU kernels.

### Search throughput

![Leela search throughput](docs/figures/search-throughput.png)

- Both custom-kernel searches keep scaling with batch size; the ORT-backed searches level off below 200 nodes/s.
- At batch 128, CPU PUCT on the custom kernels is about 4 times faster than on ORT WebGPU (739 vs 177 nodes/s).
- The GPU PMCTS tree is fastest overall, reaching 934 nodes/s at 128 particles, 1.26 times CPU PUCT on the same kernels.

### Inference throughput by model size

![Leela inference throughput at batch 32](docs/figures/inference-throughput.png)

- Median of five runs.
- The custom kernels beat ORT WebGPU on every network: 1.8 times on T1 and about 1.6 times on the larger nets.
- Throughput drops as the models grow; T1 runs three to five times faster than the larger nets on both GPU backends.
- ORT CPU WASM stays below 50 positions/s, so the GPU backends are roughly 18 to 49 times faster.

### Leela Madness tournament

![Leela Madness tournament bracket](docs/figures/tournament-bracket.png)

Models A through D increase in capability: A is Leela T1, B is T3, C is BT3 and D is T82. Each entrant pairs a model with a search tree (CPU or GPU) and an inference backend. The sample size is very small, with only 69 games across 15 short series, so the bracket is more of a fun way to compare how each network and search tree + inference competes rather than a strength ranking.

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
