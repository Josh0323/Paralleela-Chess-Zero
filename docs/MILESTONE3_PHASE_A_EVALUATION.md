# Milestone 3 Phase A Evaluation: Live Lc0 Inference

**Result.** With real Lc0 inference, GpuBatchedMcts runs complete, correct searches. Under the same recorded evaluations it is exactly equivalent to BatchedMcts.

**GPU descent did not accelerate search relative to CPU BatchedMcts under the tested workloads.**
- In median, GpuBatchedMcts was slower in every configuration: +3.4 % to +13.9 % in total time, and +0.8 % to +7.8 % in search-loop time.
- On the start position the overhead was positive in every paired repetition.
- On the seeded midgame, the measured paired ranges include both positive and negative differences, across B = 16 and 64: total time −15.6 % to +15.0 %, search-loop time −18.0 % to +12.8 %. The medians are positive. No statistical significance test was performed.

Batching, not GPU descent, is what reduced search time: 2.4–4.9× against SerialMcts.

## 1. Experiment and provenance

| Item | Value |
|---|---|
| Results | `docs/benchmarks/MILESTONE3_PHASE_A_EVAL_2026-11-28.json` (all 150 raw records) and `.csv` (summary); run stamp `2026-11-28T04-40-31-308Z` |
| Code | Phase A at `7f5e7e2`, unchanged. The tree was "dirty" only because of the four uncommitted harness files of §6; their SHA-256 values recorded at the start of the run equal the current files |
| Model | `app/public/models/t1-256x10.onnx`, the pinned SHA-256 `6b01974d…` (identical to Step 0; `matchesManifest: false` is the same field as in the Step 0 report) |
| Inference | onnxruntime-node 1.31.1, DirectML device 1 (RTX 5060), Step 0 session options |
| GPU descent | dawn.node on NVIDIA GeForce RTX 5060 Laptop GPU (D3D12) |
| Host | Intel Core Ultra 9 275HX, 31.5 GiB, Windows 10.0.26300, Node 24.22.3 |
| Power | AC-verified before and after all 4 processes; all exited 0 |
| Workload | Roots `start` and `seeded-midgame`; 800 simulations; PMCTS v4 Table 1 with unvisited value 0; SerialMcts (B = 1), and BatchedMcts and GpuBatchedMcts at B ∈ {16, 64} |
| Schedule | 1 validation process (78 s). 3 independent timing processes (236–239 s each), each with 1 warm-up and 5 measured repetitions per method. Methods are interleaved in an order rotated per repetition and run, with `gc()` before each search. That gives 15 samples per (root, method, B) |

**Inference sessions.** A DirectML session is fast only for the first batch size it runs (`docs/benchmarks/README.md`). Each process therefore creates one session per batch size (1, 16, 64) and warms it with one inference at that size. BatchedMcts and GpuBatchedMcts at the same B use the same session. The root evaluation (B = 1) and partial tail batches run on the session's slow path, equally for both. No inference code was changed.

**Timing boundaries.** Session and WebGPU-device creation are excluded; they happen once per process.

| Measure | Covers |
|---|---|
| total | create + loop (exact in every record) |
| create | the root evaluation. For GpuBatchedMcts also the shader-module and pipeline compilation and the arena upload, once per search |
| loop | every `runBatch` (SerialMcts: every `runSimulation`) until 800 simulations |
| evaluator | each `Lc0Evaluator.evaluate` call: encoding, ORT run and priors |
| GPU round | from the end of the pre-round arena flush to round readback complete: dispatch, synchronization and readback |

**Aggregation.**
- Each cell is the median and min–max of its 15 samples, plus the spread of the three per-run medians, (max − min)/median.
- Ratios are **paired**: a method's search is divided by the other method's search in the same process and repetition.
- I recomputed every summary value from the raw records, and all match exactly.

## 2. Validation (live inference, 800 simulations): PASSED

| Config | Replay-equivalent | Recorded states | Live GPU rounds STRICT | Live greedy (GPU / CPU) | Live root-visit L1 | Resolutions | Collisions | Terminal events |
|---|---|---|---|---|---|---|---|---|
| start B16 | yes | 801 | yes | d2d4 / d2d4 | 0 | 1 | 0 | 0 |
| start B64 | yes | 801 | yes | d2d4 / d2d4 | 0 | 0 | 1 | 0 |
| seeded-midgame B16 | yes | 800 | yes | h1g1 / h1g1 | 0 | 0 | 1 | 1 |
| seeded-midgame B64 | yes | 801 | yes | h1g1 / h1g1 | 0 | 0 | 4 | 0 |

**Every search was checked for:**
- tree invariants after every batch (SerialMcts: after every simulation);
- 800 simulations, with root visits summing to 800;
- a legal greedy move;
- evaluator inputs: no terminal state, ≤ B states per call, and one call per batch with evaluated leaves, sized as its BatchTrace;
- every live GPU round passing the f64-oracle checker (Lemma A, forced prefix, stops, virtual losses);
- the arena destroyed after `dispose()`.

**Two kinds of comparison:**
- **Deterministic replay.** BatchedMcts records each Lc0 evaluation. BatchedMcts and GpuBatchedMcts then replay the same table, and they produced identical BatchTraces, root visits and greedy moves.
- **Live inference.** This comparison is not assumed to be bit-identical. It nonetheless gave identical root visits in all four configurations, and identical top-5 root visits in all 60 paired timing searches.

The greedy move was the same in all 150 timed searches (75 per root): d2d4 for every start search, and h1g1 for every seeded-midgame search.

Terminal, collision and ambiguity paths occur only sparsely in this workload; their exhaustive coverage remains G14 and G17 (Phase A report).

## 3. Results

Medians of 15 searches; the min–max range is in parentheses. "Other" = loop − evaluator.

| Root | Method | B | Total ms | Create ms | Loop ms | Loop sims/s | Evaluator ms | Other ms | Calls | GPU round ms (rounds) | Resolutions | Run-median spread (total) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | Serial | 1 | 7200 (6775–7729) | 9 | 7191 | 111 | 6821 | 374 | 801 | – | – | 4.7 % |
| start | Batched | 16 | 1788 (1685–1875) | 61 | 1727 | 463 | 1469 | 313 | 51 | – | – | 4.4 % |
| start | GPU | 16 | 1971 (1884–2043) | 153 | 1817 | 440 | 1450 | 513 | 51 | 55.9 (51) | 1 | 3.9 % |
| start | Batched | 64 | 1482 (1387–1573) | 58 | 1429 | 560 | 1232 | 253 | 15 | – | – | 4.6 % |
| start | GPU | 64 | 1705 (1588–1799) | 153 | 1556 | 514 | 1261 | 448 | 15 | 21.9 (14) | 0 | 4.2 % |
| seeded-midgame | Serial | 1 | 9124 (8259–9968) | 10 | 9107 | 88 | 7851 | 1301 | 800 | – | – | 3.2 % |
| seeded-midgame | Batched | 16 | 3888 (3672–4110) | 57 | 3834 | 209 | 2587 | 1307 | 52 | – | – | 3.3 % |
| seeded-midgame | GPU | 16 | 4085 (3775–4333) | 148 | 3935 | 203 | 2604 | 1496 | 52 | 60.8 (52) | 0 | 6.3 % |
| seeded-midgame | Batched | 64 | 3662 (3408–4466) | 57 | 3606 | 222 | 2415 | 1221 | 16 | – | – | 4.1 % |
| seeded-midgame | GPU | 64 | 3862 (3510–4107) | 157 | 3711 | 216 | 2435 | 1414 | 16 | 24.6 (15) | 0 | 1.4 % |

### 3.1 Batching effect: SerialMcts / BatchedMcts (paired; median, with min–max)

| Root | B | Total speedup | Loop speedup |
|---|---|---|---|
| start | 16 | 4.02× (3.84–4.34) | 4.16× (3.97–4.50) |
| start | 64 | 4.89× (4.60–5.33) | 5.06× (4.77–5.54) |
| seeded-midgame | 16 | 2.36× (2.21–2.66) | 2.39× (2.23–2.70) |
| seeded-midgame | 64 | 2.49× (2.13–2.77) | 2.52× (2.15–2.81) |

The batching gain comes from fewer, larger evaluator calls: 801 calls become 15–52. Non-evaluator time is about the same (seeded midgame) or lower (start) under batching.

### 3.2 GPU-descent effect: GpuBatchedMcts against BatchedMcts at the same B (paired; median, with min–max)

| Root | B | Total time | Loop time | Extra setup | Extra loop | Extra non-evaluator time | GPU round time per search |
|---|---|---|---|---|---|---|---|
| start | 16 | **+11.0 %** (+5.3 to +14.4) | +5.5 % (+0.8 to +9.7) | +97 ms | +93 ms | +112 ms | 55.9 ms over 51 rounds (1.1 ms each) |
| start | 64 | **+13.9 %** (+8.6 to +23.7) | +7.8 % (+2.7 to +17.3) | +95 ms | +112 ms | +85 ms | 21.9 ms over 14 rounds (1.6 ms each) |
| seeded-midgame | 16 | **+5.8 %** (−5.3 to +14.9) | +3.4 % (−7.6 to +12.5) | +90 ms | +136 ms | +109 ms | 60.8 ms over 52 rounds (1.2 ms each) |
| seeded-midgame | 64 | **+3.4 %** (−15.6 to +15.0) | +0.8 % (−18.0 to +12.8) | +99 ms | +30 ms | +55 ms | 24.6 ms over 15 rounds (1.6 ms each) |

**Reading.**
- **Setup.** GpuBatchedMcts adds about 90–100 ms of setup per search: pipeline compilation and the arena upload, repeated for every search.
- **Search loop.** It also adds non-evaluator time: about 55–112 ms per search in median.
  - That consists of the GPU rounds (22–61 ms per search) and the arena flushes and mirror synchronization.
  - The CPU selection it replaces was 0.8–1.4 % of batch time in Step 0.
  - The rounds were not decomposed further. That would need more instrumentation, which this evaluation intentionally avoids.
- **Evaluator time.** The paired median differences between the two methods are −14 to +27 ms. In every configuration the measured paired range includes both positive and negative differences (for example −835 to +439 ms for seeded midgame, B = 64).
- **Variability.** On the seeded midgame, evaluator time varies by several hundred milliseconds between repetitions. The measured paired ranges there include both positive and negative differences: total −5.3 % to +14.9 % at B = 16 and −15.6 % to +15.0 % at B = 64; search loop −7.6 % to +12.5 % and −18.0 % to +12.8 %. On the start position, every paired repetition was slower, in both total and search-loop time. No statistical significance test was performed; the ranges are reported as measured.
- **Ambiguity resolution.** 1 CPU resolution per start-B16 search, which added 1 extra dispatch out of 51 rounds; 0 elsewhere. That is a frequency, not a measured cost.

**Conclusion.** These measurements support no acceleration claim for GPU descent. They are consistent with Step 0, where selection was ≤ 1.4 % of live batch time. Removing CPU selection cannot pay for a GPU round trip per batch plus per-search setup.

## 4. Figures

In `docs/benchmarks/figures/`, each as PNG and SVG. Every plotted number is in `phase-a-eval-plotted-values.json`; the figures are generated by `scripts/plot-phase-a-eval.py` from the raw records.

| File | Shows |
|---|---|
| `phase-a-eval-latency` | Median total time per search, one panel per root, with the same y-axis on both. The hatched segment is the median setup; the solid segment is the median total minus the median setup, so each stack sums exactly to its labelled median total |
| `phase-a-eval-throughput` | Median search-loop simulations per second, with the same y-axis on both panels |
| `phase-a-eval-gpu-overhead` | Grouped horizontal bars: the median of 15 paired GpuBatchedMcts/BatchedMcts − 1 ratios, for total latency and for the search loop, per configuration. Positive means GPU descent is slower |

Every plotted value is a median of 15 measurements (3 processes × 5 repetitions), and each value is labelled directly. The figures show no error bars. Variability is reported in §3 (min–max per cell, run-median spread, paired ranges), in `phase-a-eval-plotted-values.json` (min and max of every plotted statistic) and in the raw records of the benchmark JSON.

The colors are categorical slots 1–3 of the validated dataviz palette. Orange and aqua are below 3:1 contrast on white, so every mark carries a direct value label.

## 5. Limitations

- **Hardware and settings:** one machine, one GPU (RTX 5060) for both inference and descent, one model and one PUCT schedule; two positions at 800 simulations.
- **Evaluator time dominates:** 70–95 % of search time. It includes the CPU-side encoding and `positionFens` history replay noted in Step 0.
- **DirectML slow path:** the root evaluation and partial tail batches run on each session's slow path, equally for both batched methods.
- **What was not measured:** browser execution, other providers, and larger budgets or batch sizes.
- **Setup could be shared:** GpuBatchedMcts setup is repeated per search. A long-lived search reusing one descender would amortize it. That is not implemented and not claimed.

## 6. Files and reproduction

**Harness** (new files; no production code changed):
- `test/phase-a-eval/live.eval.ts`
- `vitest.phase-a-eval.config.ts`: `npm test` and the GPU suites do not match it.
- `scripts/eval-phase-a.mjs`

**Figures:** `scripts/plot-phase-a-eval.py`.

```powershell
node scripts/eval-phase-a.mjs --smoke                                   # every code path, tiny budget (not a benchmark)
node scripts/eval-phase-a.mjs --runs 3 --reps 5 --warmup 1 --out docs/benchmarks/<new-file>.json   # about 13 min on this machine; never overwrites
python scripts/plot-phase-a-eval.py docs/benchmarks/MILESTONE3_PHASE_A_EVAL_2026-11-28.json       # matplotlib (scripts/requirements-plots.txt)
```
