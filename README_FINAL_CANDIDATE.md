# Paralleela Chess Zero

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Final Project**

- Team: Gordon Kim, Ethan Yang, Josh Kim
- Benchmark system: Windows laptop with an Intel Core Ultra 9 275HX, NVIDIA GeForce RTX 5060 Laptop GPU and Intel integrated graphics. The live-search experiments used the RTX 5060.

## Demo

![Midgame moves and candidate arrows in Paralleela Chess Zero](docs/media/paralleela-gameplay.gif)

*A midgame sequence from our course demo, with candidate moves drawn on the board.* [Course project entry](https://github.com/CIS5650-Fall-2026/cis5650-fall-2026.github.io/pull/6)

<!-- Josh and Gordon: confirm the demo revision and active backend before we caption the capture. -->

Play against the engine or analyze a position to see its candidate moves and search statistics. Use **Move choice** to select the search and **Network runs on** to select inference. See [Build and run](#build-and-run) for the local demo.

<!-- Add a verified live demo link or full-interface recording when available. -->

## Overview

Paralleela Chess Zero is a browser-based chess engine that combines Monte Carlo Tree Search, inference with a pretrained Leela Chess Zero network, and WebGPU acceleration. We built it to see where the GPU helps the search. Our serial search follows one path, evaluates the position at the end and updates the tree before starting another path. The network can evaluate a batch, so we first changed how the CPU search collects leaves. Then we moved traversal to the GPU and measured what it cost to bring those paths back.

Particle Monte Carlo Tree Search (PMCTS) gave us another way to collect leaves. Its paths can be sampled concurrently. We tried the particle selector on its own before integrating a loop that keeps the tree, chess positions and Leela Chess Zero T1 network on the GPU during each iteration.

## Build and run

<!-- Josh and Gordon: confirm the final model artifact, checksum and clean-checkout setup. -->

Use Node.js `^22.12.0 || ^24.0.0 || >=26.0.0` and install the locked dependencies from the repository root.

```sh
npm ci
```

**Model setup is unresolved on a clean checkout.** The browser expects `app/public/models/t1-256x10.onnx`, an 80,896,300-byte file with the SHA-256 in the [model manifest](app/public/models.json). The manifest lacks the source URL required by `npm run fetch-models`. The documented route converts the T1 256x10 distilled weights with `lc0 leela2onnx`. We still need to verify a conversion that reproduces the accepted bytes. The ONNX model used in the Node benchmarks has a different hash and fails the browser checksum. [Original lc0 weights listing](https://lczero.org/play/networks/bestnets/)

Once the matching model is in place, run `npm run dev` and open the localhost URL printed by Vite. For a local production preview, run `npm run build:app` and `npm run preview`. The default settings use CPU inference and serial PUCT. GPU modes require a WebGPU-enabled browser and a working adapter.

## How we choose a move

```mermaid
flowchart LR
    A["Board and move history"] --> B["Web Worker"]
    B --> C["Select paths through the tree"]
    C --> D["Apply chess rules at the leaves"]
    D -->|Ongoing position| E["Encode the position and run lc0"]
    D -->|Checkmate or draw| F["Score the outcome from the rules"]
    E --> G["Expand leaves and back up values"]
    F --> G
    G -->|Budget remains| C
    G -->|Search complete| H["Choose a move at the root"]
    H --> I["Play or show the move"]
```

The board sends a starting FEN and the moves played since then to a Web Worker. Replaying the moves gives us the history for repetition checks and the 112 input planes the network expects. At an ongoing leaf, we turn the network's scores for legal moves into probabilities called *priors*. We use win probability minus loss probability as the value for the side to move. For checkmate and draws, the rules supply the value directly. Policy-only mode evaluates the root and plays the legal move with the highest prior.

### Where the work runs

```mermaid
flowchart TB
    A["Serial PUCT: CPU search, one position per network call"]
    B["Batched PUCT: CPU search, several leaves per call"]
    C["GPU-batched PUCT: GPU descent, CPU expansion and backup"]
    D["Standalone PMCTS: GPU particle walks, CPU expansion and backup"]
    E["Resident PMCTS: GPU iteration and inference, CPU setup and final choice"]
    A --> B
    B --> C
    C -->|Change search algorithm| D
    D -->|Keep leaves and updates on the device| E
```

*The arrows show the experimental progression. The PUCT modes can all use the selected evaluator. The standalone PMCTS benchmark used DirectML inference in Node. Browser GPU PMCTS requires the resident custom network.*

In the browser, the GPU network setting tries our custom WGSL network first, then attempts ONNX Runtime WebGPU, with WASM as the CPU fallback. The ORT WebGPU fallback still needs browser verification. When the custom resident network is unavailable, CPU PMCTS runs the search with the available evaluator. Standalone GPU particle traversal has no separate UI setting.

## Implementation

### Serial and batched CPU PUCT

Our serial CPU search follows one path at a time. At each node, PUCT balances the estimated value of a move against its prior and how often it has been explored. Each simulation updates visit counts and values along the path, changing the value’s sign as the player changes. At the root, we play the most-visited move, breaking ties by prior and then move ID.

To collect several leaves for one inference call, we apply *virtual loss*, a temporary penalty along each path already selected in the batch. This gives later traversals a chance to find different leaves. The browser gathers up to eight leaves, and a collision can end collection early.

### WebGPU edge scoring and descent

We first scored the outgoing edges of independent nodes on a fixed snapshot. A workgroup can score the edges of a node in parallel and reduce them to one winner. When we moved to full descent, we kept the walks in order: each edge leads to the next node, and each walk leaves virtual losses that the next walk needs to see. One invocation advances the walk and writes the penalties after the workgroup has chosen the edge.

The worker reads the paths back, resolves choices that are ambiguous at GPU precision, and applies moves, expands leaves and backs up values on the authoritative CPU tree. That split let us measure what changing traversal alone did to search time. [Fixed-snapshot selector specification](docs/MILESTONE2_GPU_SELECTION_SPEC.md) · [Batched descent specification](docs/MILESTONE3_GPU_DESCENT_SPEC.md)

### Particle traversal and weighted backup

![Ordered PUCT picks alongside concurrent PMCTS particle paths](docs/media/puct-vs-pmcts-traversal.png)

*Each PUCT pick leaves a virtual loss for the next walk. PUCT updates edge visit counts and value sums, while PMCTS samples paths together, merges duplicate endpoints and backs up weighted node values.*

PMCTS samples all the paths in an iteration from the same policy snapshot. We gave each particle one WGSL invocation in the standalone experiment. It reads the shared tree and integer sampling thresholds, draws its own path and writes to its own output slots. The walks need neither atomics nor barriers because their outputs are disjoint. The CPU expands and evaluates the leaves through the selected evaluator, then handles backup.

We use importance weights to account for sampling paths from a proposal that differs from the target policy. After expanding a leaf, we adjust its weight using the updated policy at the final edge's parent. We merge trajectories ending at the same edge and normalize the remaining weights for each node. The effective sample size is the inverse of the sum of squared normalized weights. It sets how strongly the new estimate updates the node, so a batch dominated by a few weights has less influence than an evenly weighted batch. [PMCTS specification](docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md)

![Standalone PMCTS data flow between WebGPU traversal and the CPU host](docs/media/standalone-pmcts-data-flow.png)

*In the standalone experiment, we upload changed tree nodes and read the particle paths back. The CPU handles new leaves, expansion and backup, and invokes batched GPU inference through DirectML.*

### GPU chess rules and position encoding

To expand leaves without reading paths back, we apply moves to packed boards on the GPU. Our WGSL rules follow the CPU mailbox implementation for legal replies and king safety, including castling, en passant and promotions. Position records link back to their predecessors. We use those links for repetition checks and to build the eight history slices and auxiliary planes from the side-to-move's perspective. After inference, we map legal moves to lc0 policy indices and normalize their logits on the device.

### Custom WGSL inference and the resident loop

We extract the T1 attention network’s weights from ONNX and upload them when creating the network. The forward pass embeds the planes, runs attention and feed-forward layers, and produces policy logits and win/draw/loss probabilities. We tile the dense multiplications across workgroups. For some small shapes, we also split the dot-product dimension and reduce partial sums to expose more parallel work. With `shader-f16`, the kernels use f16 storage and f32 accumulation in the matrix multiplications. Other adapters use the f32 path.

In the resident loop, the particles still walk concurrently. We use workgroup barriers after the walks to group leaves in the same dispatch. The next kernels apply chess rules, expand distinct leaves and build a network batch. The network reads those inputs and writes its outputs in GPU buffers. The remaining kernels apply the priors, reweight and merge trajectories, back up values and refresh the sampling policy. The CPU prepares the root and history, submits the work and reads back the tree to choose the move using PMCTS's root policy.

<!-- Josh and Gordon: verify the final browser routing, fallback order, batch and particle settings, and CPU/GPU boundary against the submission revision. -->

## Performance analysis

### Methodology

The historical measurements below cover inference calls, live PUCT search and standalone PMCTS selector offload in Node. The PUCT descent and PMCTS selector experiments used the start position and a seeded midgame, with the same T1 benchmark model and DirectML inference on the RTX 5060 Laptop GPU. Each search configuration had three timing processes, each with one warmup and five measured repetitions. Total search time includes per-search setup and the loop. Device and inference-session creation happen before that timer. Reported overheads use paired comparisons from the same process and repetition.

### Neural inference

![Node ONNX Runtime inference throughput by batch size](docs/benchmarks/figures/inference-throughput.png)

*Repeated Node ONNX Runtime measurements on the benchmark laptop. Timed calls use pre-encoded positions and include upload, network execution and readback. Model loading, encoding and search are outside the timer.*

At batch 1, the DirectML NVIDIA and 16-thread CPU latency ranges overlapped. DirectML on NVIDIA reached about 3,630 positions/s at batch 128, Node WebGPU on NVIDIA peaked near 1,870 positions/s at batch 64, and the best CPU configuration reached about 461 positions/s at batch 32. An early experiment reused DirectML sessions across batch sizes. We found that the first batch shape ran much faster than subsequent shapes in a reused session, so we repeated the comparisons with a fresh process and session per configuration and batch size. These are Node provider results for the benchmark model, which differs from the model pinned by the browser manifest. [Inference methodology and session diagnostic](docs/benchmarks/README.md#inference)

### From edge scoring to batched search

![Fixed-snapshot PUCT selection](docs/benchmarks/figures/puct-selection.png)

*AC-powered measurements on the RTX 5060 Laptop GPU and Intel integrated graphics. One edge is selected per input node on a fixed snapshot. The report separates serialization, upload, kernel and host-observed timings.*

GPU selection beat the original CPU reference starting at batch 256. The lean CPU selector was faster at every measured batch size. [Selection results and raw-data links](docs/benchmarks/README.md#gpu-puct-selection)

![Total search latency for serial PUCT, CPU batching and GPU descent](docs/benchmarks/figures/phase-a-eval-latency.png)

*Median total time for 800 simulations per root with DirectML inference on the RTX 5060 Laptop GPU. Bars include per-search setup and the search loop. The experiment used batches of 16 and 64. The browser uses eight.*

CPU batching reduced roughly 800 evaluator calls to between 15 and 52. The paired total-time comparison favored CPU batching over serial by about 2.4× to 4.9×. At equal batch sizes, GPU descent added 3.4% to 13.9% to median paired total time. Pipeline setup, synchronization and keeping the GPU buffers in step with the CPU tree contributed overhead. Some midgame pairs favored GPU descent, while all four paired medians favored CPU traversal. [PUCT descent report and reproduction commands](docs/MILESTONE3_PHASE_A_EVALUATION.md)

### Standalone PMCTS selector

![Total search latency with CPU and GPU particle selection](docs/benchmarks/figures/phase-b-eval-latency.png)

*Median total time, including per-search setup, with DirectML inference and Dawn on the RTX 5060 Laptop GPU. We used 16, 64 or 256 particles per iteration and 4,096 nominal trajectories per search. Expansion and backup stayed on the CPU in both runs of each pair.*

GPU selection added 0.9% to 3.3% to median paired total time. The total-latency bars are close because selection accounts for little of the search.

![Time spent in PMCTS selector calls over a search](docs/benchmarks/figures/phase-b-eval-selector-latency.png)

*The same standalone PMCTS workloads. GPU selector time includes upload, dispatch, readback and decoding.*

CPU selection took about 2.6 to 8.8 ms over a whole search. A GPU selector call took about 1.7 to 2.6 ms per iteration. Larger batches required fewer iterations and fewer host round trips.

![Unique nonterminal leaf evaluations in standalone PMCTS](docs/benchmarks/figures/phase-b-eval-unique-leaves.png)

*Network work at the same nominal trajectory budget. Multiple particles can reach the same leaf, and terminal positions are scored by the rules.*

Across the workloads, 3,039 to 4,062 unique nonterminal leaves reached the evaluator per search. This is why we report both unique evaluations and trajectories when interpreting throughput. [PMCTS selector report and reproduction commands](docs/MILESTONE3_PHASE_B_EVALUATION.md)

The selector experiment showed where we paid for handing paths back to the host. In the resident loop, we keep those paths on the GPU for leaf processing and inference, removing that per-iteration readback. We have no controlled end-to-end browser timing for that loop in the results above.

### Data and reproduction

| Experiment | Data and instructions |
|---|---|
| Fixed-snapshot selection | [AC run JSON](docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH_AC.json) · [Method and prior run](docs/benchmarks/README.md#gpu-puct-selection) |
| Node inference | [Repeated-run JSON](docs/benchmarks/MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.json) · [Session-reuse diagnostic](docs/benchmarks/MILESTONE2_INFERENCE_DML_DIAGNOSTIC_2026-11-17.md) |
| Batched PUCT descent | [JSON](docs/benchmarks/MILESTONE3_PHASE_A_EVAL_2026-11-28.json) · [CSV](docs/benchmarks/MILESTONE3_PHASE_A_EVAL_2026-11-28.csv) · [Runner](scripts/eval-phase-a.mjs) |
| Standalone PMCTS selection | [JSON](docs/benchmarks/MILESTONE3_PHASE_B_EVAL_2026-11-29.json) · [CSV](docs/benchmarks/MILESTONE3_PHASE_B_EVAL_2026-11-29.csv) · [Runner](scripts/eval-phase-b.mjs) |

## Testing and validation

```sh
npm test
npm run test:gpu
npm run check
npm run typecheck:app
```

The CPU suite covers legal moves, special moves, terminal outcomes, encoding and tree statistics. The hardware suite uses Dawn in Node. Our earlier PUCT validation compared CPU-batched PUCT with GPU descent under the same recorded evaluations. [PUCT descent validation](docs/MILESTONE3_PHASE_A_EVALUATION.md)

- **Standalone particle selection.** The CPU and GPU selectors returned byte-identical paths, lengths and end records in all **4,608 selection rounds**. We checked 2,304 rounds on the RTX 5060 Laptop GPU and 2,304 on Intel integrated graphics. With a deterministic evaluator, we also passed **24 whole-search comparisons**, 12 per adapter. The iteration traces, trees, root outputs and evaluator call sequences matched. [GPU particle selector test report](docs/MILESTONE3_PHASE_B_REPORT.md)
- **Recorded lc0 evaluations.** A separate validation ran **24 searches across six configurations**. Each configuration included two live searches and two replays of the evaluations recorded in the CPU-selected live search. All **12 recorded-evaluation replays** matched their recordings bit for bit, including iteration traces, trees, root outputs and evaluator call sequences. [PMCTS replay validation](docs/MILESTONE3_PHASE_B_EVALUATION.md)

These results validate the standalone traversal paths under the tested conditions. The integrated hardware suite also compares GPU and CPU PMCTS trees with a deterministic test network. The latest integrated browser build still needs runtime verification, and PMCTS move quality with the live network remains an open question.

## Limitations and next steps

- **Model setup and fallback.** We still need a reproducible model setup and a browser check of the fallback path.
- **Move quality.** We plan to compare PMCTS with PUCT on tactical positions and in controlled games before drawing conclusions about strength.
- **Browser timing.** Integrated PMCTS uses 16 particles per iteration and rounds the requested budget up to a full iteration. Compare browser latency and unique network evaluations alongside each algorithm’s own budget.
- **Chess rules.** Threefold repetition and the fifty-move rule end the game automatically. Dead-position detection covers the implemented insufficient-material cases. Loading a FEN starts history at that position. [Chess rules notes](docs/CHESS_ADAPTER.md)

## References and credits

- David Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science 362, 1140–1144 (2018). [AlphaZero paper](https://doi.org/10.1126/science.aar6404)
- Yaniv Oren, Viliam Vadocz, Joery A. de Vries, Wendelin Böhmer, Matthijs T. J. Spaan and Hendrik Baier, *Particle Monte Carlo Tree Search*, arXiv:2605.08982v4 (2026). [PMCTS paper](https://arxiv.org/abs/2605.08982v4)
- Leela Chess Zero provides the pretrained `T1-256x10-distilled-swa-2432500` network. [Lc0 network listing](https://lczero.org/play/networks/bestnets/)
- The browser board uses Chessground, licensed GPL-3.0-or-later. We also use chess.js, ONNX Runtime, Dawn’s Node binding, Vite and Vitest. [Chessground](https://github.com/lichess-org/chessground) · [Project dependencies](package.json)
- See the [paper traceability notes](docs/PAPER_TRACEABILITY.md) for the mapping from research references to implementation and tests.
- AI assistance was used to prepare this README draft.
