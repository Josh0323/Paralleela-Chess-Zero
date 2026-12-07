# Paralleela Chess Zero

* Gordon Kim: [@rlarkdfus](https://github.com/rlarkdfus)
* Josh Kim: [@Josh0323](https://github.com/Josh0323)
* Ethan Yang: [@eyang72004](https://github.com/eyang72004)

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


## Overview

Each side has its own engine settings and a configurable time limit per move. The network, tree implementation, and the backend together set how strong the moves are and how fast the search runs.

### Leela Chess Zero

AlphaZero replaces a handcrafted evaluation engine such as StockFish with a neural network trained by self-play. Given a position, the network returns a *policy*, a prior probability for each move, and a *value*, the expected result. The search uses the policy to choose which moves to explore and the value to score positions it stops at. We use lc0's published networks and did not train them ourselves.

### The network

lc0's networks are transformers that treat the board as 64 tokens, one per square. The input is 112 planes of 8×8: the last eight positions plus castling rights, side to move and the fifty-move counter. An embedding projects each square to a vector, then a stack of encoder blocks runs self-attention between squares followed by a feed-forward layer, each with a residual connection and layer norm. lc0's *smolgen* adds a position-dependent bias to the attention scores. Three heads read the result: policy over 1858 possible moves, value as win/draw/loss, and moves left. A name such as 768x15x24h means 768-wide embeddings, 15 encoder blocks and 24 attention heads.

| Network | Size |
|---|---|
| T1 256x10 distilled | 81 MB |
| T3 512x15x16h distilled | 342 MB |
| T82 768x15x24h | 379 MB |
| BT3 768x15x24h | 410 MB |

### Search tree

| Tree | Search | Description |
|---|---|---|
| CPU | MCTS | Builds a tree of moves one walk at a time. Each walk follows the most promising moves by the Predictor + Upper Confidence bounds applied to Trees (PUCT) formula, has the network evaluate where it ends, and updates scores on the way back. |
| GPU | PMCTS | Sends out many independent walks, called *particles*, at once. The tree, chess rules and network all stay on the GPU, so the CPU only reads back the final move. |

### Inference backend

Backend picks what runs the network under a CPU tree:

| Backend | Runs on |
|---|---|
| ONNX Runtime CPU | ONNX Runtime on WebAssembly |
| ONNX Runtime GPU | ONNX Runtime's WebGPU backend |
| Kernels | custom WGSL lc0 network |

## GPU Implementation

### lc0 network in WGSL

Our lc0 network runs as WGSL compute shaders, and a whole forward pass is one compute pass. Each square of each position is one row of the activation matrix, so a batch of 32 positions turns every layer into a 2,048-row matrix multiply. An encoder block is 13 dispatches of three kernels:
- matmuls, for the QKV projection, the output projection, the two feed-forward layers and lc0's smolgen branch;
- attention, which also adds the smolgen bias;
- layer norm.

The matmul adds the bias, the activation and the residual before it writes its output, so none of these needs its own pass. Weights and activations are stored as f16, and the weights are uploaded once and stay on the GPU. Each 16-wide slice of K is summed in f16 and added into an f32 total, and activation functions run in f32 because Mish overflows f16.

### PMCTS on the GPU

Batched MCTS picks leaves one at a time. Each walk adds a virtual loss to its path so the next walk goes somewhere else, which means every walk depends on the one before. Particle MCTS instead samples all N particles independently, from a flattened version of the improved policy. It then corrects for the flattening with importance weights (target probability ÷ sampling probability), so each particle can be its own GPU thread. One iteration has five steps:
1. `select_paths` walks each particle from the root until it reaches a new leaf or the end of the game.
2. `expand` gives particles that reached the same leaf one shared new node, with its legal moves.
3. `encode_planes` and then the network evaluate all new leaves in one batch.
4. `evaluate` stores each leaf's priors and value.
5. `backup` merges particles that ended at the same leaf, adding their weights, and updates every node on their paths with a weighted average.

The CPU only queues each iteration and keeps one in flight, so the GPU always has work waiting.

### Where the architecture and encoding come from

- **Architecture:** the transformer design and smolgen are described in lc0's [Transformer Progress](https://lczero.org/blog/2024/02/transformer-progress/) post. The exact layer layout comes from the ONNX graph that lc0's [`leela2onnx`](https://github.com/LeelaChessZero/lc0/blob/v0.32.1/src/tools/leela2onnx.cc) converter produces. The weight loader looks up each tensor by the name the converter gives it and rejects any graph that doesn't match the architecture the kernels implement.
- **Input encoding:** the input planes follow lc0's `INPUT_CLASSICAL_112_PLANE` format from [`encoder.cc`](https://github.com/LeelaChessZero/lc0/blob/v0.32.1/src/neural/encoder.cc), including the board flip when black is to move. The fifty-move plane is left unscaled because [lczero-training](https://github.com/LeelaChessZero/lczero-training) folds that scaling into the first layer's weights.
- **Policy output:** the policy table is copied from the same `encoder.cc`.

## Performance Analysis

> **A note on ORT CPU (WASM):** GitHub Pages doesn't send the cross-origin isolation headers that WASM threads need, so on the deployed site ORT CPU falls back to a single thread and is much slower than the numbers below. Build and run it locally if you want to reproduce them. We only include ORT CPU as a baseline anyway. The comparison we actually care about is ORT GPU (WebGPU) versus the custom WebGPU kernels.

### Search throughput

![Leela search throughput](docs/figures/search-throughput.png)

The two searches running on the custom kernels get faster as the batch grows, while both ORT-backed searches flatten out under 200 nodes/s. At batch 128, the same CPU PUCT search does 739 nodes/s on the custom kernels and 177 on ORT WebGPU, roughly 4x. The GPU-side PMCTS tree is the fastest of all at 934 nodes/s with 128 particles, about 26% ahead of CPU PUCT on the same kernels.

One caveat to note is that PMCTS counts a "node" for every particle trajectory, so each iteration adds the full particle count. But particles often end up on the same leaf, and duplicates get merged before evaluation, so the meainingful ndoes/s could be 20-30% less. This is still a subsantial increase from any ORT implementation and very similar to the batched CPU Tree with custom WebGPU Kernels.

### Inference throughput by model size

![Leela inference throughput at batch 32](docs/figures/inference-throughput.png)

The custom kernels beat ORT WebGPU on every network we tried: about 1.8x on T1 and about 1.6x on the three larger nets. Bigger models are noticeably slower, but they're usually stronger. A larger network is better at picking out good moves and at judging which side a position favors. So each evaluation is worth more, and that can make up for searching fewer positions.

### Why is ORT GPU slower?

![Leela inference per-kernel GPU time](docs/figures/gpu-kernel-profile.png)

A profile of every GPU kernel in a single forward pass (T1, batch 32) showed that ORT uses 187.8 ms of GPU time, while the custom kernels use 39.4 ms.

Most of the gap is in the dense layers. ORT's graph optimizer fuses each MatMul and its bias Add into a single Gemm (general matrix multiply), and ORT's WebGPU backend runs every Gemm through a slow kernel called `GemmShared`. With optimization off, ORT uses its faster MatMul kernel for those layers instead, and throughput at batch 32 roughly doubles. That confirms the fused Gemm path is the bottleneck. (The charts above use ORT's default settings.)

### Leela Madness tournament

![Leela Madness tournament bracket](docs/figures/tournament-bracket.png)

For fun, we ran a 16-entrant knockout bracket. Each entrant is a network paired with a search tree (CPU or GPU) and an inference backend with a search budget of 1 second (bullet style). Models A through D get stronger in order: A is Leela T1, B is T3, C is BT3 and D is T82.

The winner was Model B (T3) on the GPU tree with the custom kernels, beating Model A on the GPU tree with the custom kernels in the final. Every ORT CPU entrant went out in the first round, which fits the throughput numbers: they simply search far fewer nodes in the same time. It's also interesting to see that the two models in the finals were models A and B, the two smallest models. This suggests that in this tournament format, inference throughput was potentially more important than move quality.

The bracket is not an objective measure of strength beacuse of its low time control and low sample size, but it is a fun way to see how each model/tree implementation stacks against each other.

## Known limitations

- PMCTS reports no W/D/L and rounds the node budget up to a multiple of 16.
- lc0 networks with a 64-dimensional attention head depth are not supported.

## References

- D. Silver et al., "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm," 2017.
- Oren et al., "Particle Monte Carlo Tree Search," arXiv:2605.08982.
- [Leela Chess Zero](https://lczero.org/) and its networks.
- Leela Chess Zero, "[Transformer Progress](https://lczero.org/blog/2024/02/transformer-progress/)," 2024. The transformer architecture and smolgen.
- [lc0](https://github.com/LeelaChessZero/lc0) v0.32.1: the [`leela2onnx`](https://github.com/LeelaChessZero/lc0/blob/v0.32.1/src/tools/leela2onnx.cc) converter, and the input encoding and policy table in [`encoder.cc`](https://github.com/LeelaChessZero/lc0/blob/v0.32.1/src/neural/encoder.cc).
- [lczero-training](https://github.com/LeelaChessZero/lczero-training): the input scaling folded into the first layer.
- [ONNX Runtime Web](https://onnxruntime.ai/), [chessground](https://github.com/lichess-org/chessground), [chess.js](https://github.com/jhlywa/chess.js).

## License

`@lichess-org/chessground` is GPL-3.0-or-later and the lc0 policy table (`src/engine/lc0/policy-table.ts`) is copied from lc0 (GPL-3.0), so the built UI is GPL-3.0.
