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

### Inference Backend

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

## Experimental evaluation

### Earlier search experiments

CPU PUCT batching uses virtual loss to gather multiple leaves per inference call. In Phase A, CPU batching reduced total search time by 2.4 to 4.9 times versus serial PUCT on the tested positions. Moving only batched tree descent to the GPU increased median total time by 3.4-13.9% versus CPU batched PUCT. The earlier isolated WebGPU selector also trailed the lean CPU selector at every measured batch size. Phase B explored concurrent GPU particle selection with live inference. These prototype measurements have different scopes from the integrated GPU-resident PMCTS path used in the tournament. [Milestone archive](https://github.com/Josh0323/Paralleela-Chess-Zero/tree/2ba2975c4bd172c23c2fdf6d7311de0db7a23b4a/docs)

### Controlled T1 comparison

We first held CPU PUCT, model and positions fixed and compared four inference configurations on an Intel Core Ultra 9 275HX and NVIDIA RTX 5060 Laptop GPU under Windows, Node 24 and Dawn D3D12. We tested batches 1, 8, 16, 32, 64 and 128 with five repetitions. Inference used pre-encoded positions and awaited CPU-visible outputs. Search used a separate nominal two-second budget on the start position and two midgames. The figures below are medians at each configuration's best measured batch.

| Inference configuration | Batch | Inference positions/s | CPU PUCT nodes/s | Nodes/move |
| --- | ---: | ---: | ---: | ---: |
| ORT CPU WASM FP32, four threads | 128 | 103.6 | 103.9 | 238.7 |
| ORT WebGPU FP32 | 64 | 1,647.7 | 1,293.1 | 2,644.3 |
| Custom WGSL FP32 | 128 | 2,629.5 | 1,729.8 | 3,524.0 |
| Custom WGSL FP16 mixed | 128 | 3,463.6 | 2,153.6 | 4,334.7 |

At batch 128, FP16 mixed reached 1.32 times the custom FP32 inference throughput and 1.24 times its CPU PUCT rate. ORT WebGPU trailed WASM at batch 1. At batch 64, the FP32 GPU inference ranges overlapped. At batch 32, FP16 mixed search trailed custom FP32 and one search took 28 seconds. A separate earlier CPU PUCT match with a two-second budget and batch cap 32 ended 34 wins, zero losses and one draw for custom WGSL over WASM. It was separate from the tournament below, and its logs do not establish byte-identical model provenance.

### Four-model benchmark and tournament entrants

| ID | Published lc0 network | Embedding width | Blocks | Heads | Tested ONNX SHA-256 prefix |
| --- | --- | ---: | ---: | ---: | --- |
| M1 | T1-256x10-distilled-swa-2432500 | 256 | 10 | 8 | `0e2699c19b61` |
| M2 | t3-512x15x16h-distill2-swa-03477500 | 512 | 15 | 16 | `768706b7a824` |
| M3 | BT3-768x15x24h-swa-2790000 | 768 | 15 | 24 | `44e38111c730` |
| M5 | T82-768x15x24h-swa-7464000 | 768 | 15 | 24 | `7273828e9e17` |

M1 uses the retained local T1 export. M2 and M3 were converted from official weights with lc0 0.32.1. M5 uses the checksum-verified T82 ONNX from the team release. The T1, T3 and BT3 release files differ from the tested local exports. BT4 retained its original M4 ID and was excluded after its FP16 policy error exceeded the validation bound. [Official network catalogue](https://lczero.org/play/networks/bestnets/). [Team model release](https://github.com/Josh0323/Paralleela-Chess-Zero/releases/tag/models-v1)

| ID suffix | Search | Inference |
| --- | --- | --- |
| A | CPU PUCT | ONNX Runtime CPU WASM FP32, four threads |
| B | CPU PUCT | ONNX Runtime WebGPU FP32 |
| C | CPU PUCT | Custom WGSL FP16 mixed accumulation |
| D | Integrated GPU-resident PMCTS | Custom WGSL FP16 mixed accumulation |
| F (benchmark only) | CPU PUCT | Custom WGSL FP32, matched-precision baseline against B |

The extended matrix plans 116 cells across four models. A, B, C and F each use batches 1, 8, 16, 32, 64 and 128. D uses 16, 32, 64, 128 and 256 particles. Fresh workers warm the network and search before timing. Each cell has five repetitions, each with three nominal one-second searches on the starting position and two fixed midgames. PUCT cells also take five separate inference windows of at least one second, including CPU-visible output readback. D keeps chess rules, encoding, network evaluation and the particle loop on the same device. D has a 4,096-trajectory cap and no separate inference window.

**Final coverage:** 116/116 successful cells (100%), with zero failed or missing cells in the final matrix. All 480 inference windows and 1,740 search samples were verified against the per-cell records. Earlier GPU-loss attempts were retained separately and are outside these counts.

| Model | A / 6 | B / 6 | F / 6 | C / 6 | D / 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 6 | 6 | 6 | 6 | 5 |
| M2 | 6 | 6 | 6 | 6 | 5 |
| M3 | 6 | 6 | 6 | 6 | 5 |
| M5 | 6 | 6 | 6 | 6 | 5 |

At batch 32, each cell below gives **inference positions/s / PUCT nodes/s / PUCT nodes per move**. The inference rate is the median across five windows. The search values are medians across 15 position searches, using actual wall time for nodes/s.

| Model | A: WASM FP32 | B: ORT WebGPU FP32 | F: WGSL FP32 | C: WGSL FP16 mixed |
| --- | ---: | ---: | ---: | ---: |
| M1 | 47.6 / 45.6 / 52.0 | 1,173.1 / 1,091.6 / 1,139.0 | 2,093.7 / 1,676.5 / 1,718.0 | 2,124.8 / 1,909.2 / 1,942.0 |
| M2 | 15.7 / 15.7 / 29.0 | 425.3 / 415.0 / 445.0 | 573.1 / 564.7 / 573.0 | 683.1 / 637.1 / 660.0 |
| M3 | 8.9 / 8.6 / 13.0 | 272.8 / 259.8 / 276.0 | 349.7 / 339.7 / 363.0 | 439.4 / 417.3 / 436.0 |
| M5 | 16.5 / 15.5 / 20.0 | 294.8 / 292.5 / 307.0 | 389.3 / 370.1 / 397.0 | 466.4 / 448.7 / 467.0 |

Integrated PMCTS throughput is reported separately. Each entry gives **median particle trajectories/s** across the 15 searches. Expanded nodes, evaluated positions, padded inference slots and completed iterations are recorded separately. A trajectory can traverse multiple edges and need no new network evaluation.

| Model | 16 particles | 32 particles | 64 particles | 128 particles | 256 particles |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 2,468.2 | 2,763.8 | 3,001.9 | 3,140.3 | 3,375.0 |
| M2 | 754.7 | 789.3 | 798.2 | 787.6 | 704.0 |
| M3 | 489.5 | 502.3 | 499.1 | 484.5 | 465.4 |
| M5 | 468.3 | 480.2 | 494.3 | 483.7 | 474.3 |

The table below gives the best observed median for each configuration, with the batch or particle count in parentheses. Use the batch-32 table for same-batch comparisons.

| Model | A inference positions/s | B inference positions/s | F inference positions/s | C inference positions/s | D trajectories/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 59.2 (8) | 1,686.3 (128) | 2,363.5 (128) | 2,643.7 (64) | 3,375.0 (256) |
| M2 | 15.7 (32) | 460.1 (128) | 621.0 (128) | 829.9 (128) | 798.2 (64) |
| M3 | 11.3 (128) | 298.6 (64) | 399.3 (128) | 536.1 (128) | 502.3 (32) |
| M5 | 16.5 (32) | 312.9 (64) | 415.5 (128) | 531.8 (128) | 494.3 (64) |

At batch 32, custom FP32 delivered 1.78, 1.35, 1.28, 1.32 times ORT WebGPU inference throughput for M1, M2, M3 and M5, respectively. The corresponding mixed FP16 to custom FP32 ratios were 1.01, 1.19, 1.26, 1.20. The greatest measured PMCTS rate occurred at different particle counts across models. These rates measure search work and do not establish playing strength.

All 1,740 timed search calls exceeded one second in end-to-end wall time. The engine starts the deadline after root initialization and finishes the last in-flight step. The longest benchmark search took 8.48 seconds in BT3 WASM at batch 128. This was separate from the tournament stall discussed below.

On three fixed validation positions, all selected configurations passed their precision-specific checks against WASM. Across B and F the maximum policy-logit error was 5.11e-5 against a 1e-4 bound. Across FP16 configurations the maximum was 0.02028 against a 0.05 bound, and the top legal moves agreed. BT4 reached 0.07561, with 42 logits over the same bound. ORT WebGPU placed two audited positional-shape operations on CPU for M1 and M5; the other placed nodes ran through WebGPU. M2 and M3 reported all placements on WebGPU. D3D12 is the graphics API beneath Dawn. DirectML was outside this comparison.

### Leela Madness tournament

The 16 entrants used all four models crossed with configurations A through D. Seed 565032 generated the initial bracket. Batch or particle settings were selected before play by the median expanded-node rate over three calibration positions under the nominal one-second budget. Games alternated colors and each pair shared a seeded four-ply opening. A series required at least three points and a lead; after a tie at three or more, the next decisive game broke the tie. Wins counted one point and draws half a point. The safeguard was 12 games per series and 160 searched plies per game.

Adjudication required both sides' latest root predictions to favor the same color with at least 95% win probability for ten consecutive plies. PMCTS used its unbacked resident root network WDL for that rule. Time limits were nominal: root evaluation and a final in-flight step can extend elapsed time. Execution failures did not award points.

| Round | Entrants | Score | Advances | Games |
| --- | --- | ---: | --- | ---: |
| Round of 16 | M3-B vs M3-C | 2-3 | M3-C | 5 |
| Round of 16 | M1-A vs M5-C | 1.5-3.5 | M5-C | 5 |
| Round of 16 | M2-C vs M2-A | 3-0 | M2-C | 3 |
| Round of 16 | M5-A vs M2-D | 0-3 | M2-D | 3 |
| Round of 16 | M1-C vs M1-D | 2-3 | M1-D | 5 |
| Round of 16 | M3-D vs M3-A | 3-0 | M3-D | 3 |
| Round of 16 | M5-D vs M5-B | 2-3 | M5-B | 5 |
| Round of 16 | M2-B vs M1-B | 1-3 | M1-B | 4 |
| Quarterfinal | M3-C vs M5-C | 3.5-1.5 | M3-C | 5 |
| Quarterfinal | M2-C vs M2-D | 2.5-3.5 | M2-D | 6 |
| Quarterfinal | M1-D vs M3-D | 3-2 | M1-D | 5 |
| Quarterfinal | M5-B vs M1-B | 2.5-3.5 | M1-B | 6 |
| Semifinal | M3-C vs M2-D | 1-3 | M2-D | 4 |
| Semifinal | M1-D vs M1-B | 3.5-1.5 | M1-D | 5 |
| Final | M2-D vs M1-D | 3-2 | M2-D | 5 |

**M2-D, T3-512x15x16h with integrated GPU-resident PMCTS and custom WGSL FP16 mixed inference, defeated M1-D, T1-256x10 with the same engine configuration, 3-2.** The final had **four draws and one adjudicated win** for M2-D. Across all **69 games and 15 decided series**, there were 36 adjudications, six checkmates, 19 threefold-repetition draws, five insufficient-material draws and three move-limit draws.

This bracket provides results under the recorded conditions. It does not establish Elo or isolate the effect of model size, configuration, or search work. A completed M1-D move took 882.469 seconds and returned 34 iterations, 1,995 evaluated positions and 2,176 trajectories. The recorded counts do not establish a cause for the stall. The game and its series outcome were preserved. The run also crossed GPU-loss and reboot boundaries, including completed CPU cells measured while the GPU was unavailable.

### Reproduction

The historical experiments have separate harnesses and pinned inputs in the [milestone archive](https://github.com/Josh0323/Paralleela-Chess-Zero/tree/2ba2975c4bd172c23c2fdf6d7311de0db7a23b4a/docs). The final comparisons use the retained Selfplay source snapshot based on `aed2172f1eb891871b8832a97bd07c0a1cf1c302` plus the experimental harnesses, Windows, Node 24, and the SHA-pinned ONNX files. In that experimental checkout, run `node scripts/inference-benchmark/run.mjs --allow-webgpu-shape-cpu --with-fp16` for the controlled T1 run. For the extended run, use `node --import ./scripts/extended-eval/loader.mjs scripts/extended-eval/run.mjs --out <run-directory> --phase all` with the selected-model registry and exact exports. The extended experiment records individual repetitions, calibration, bracket, model hashes, placement logs, moves and PGNs. These final harnesses and raw records are retained in the experimental workspace and are not bundled in this README update.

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
