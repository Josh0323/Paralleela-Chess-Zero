# Milestone 3 Step 0: Batched MCTS Phase Profiling Findings

Status: **final.** This is the record of the reduced Step 0 experiment and the architecture decision it supports. Implementation follows `docs/MILESTONE3_GPU_DESCENT_SPEC.md`.

## 1. Result in one paragraph

On the shipped batched PUCT search (`BatchedMcts`, `b433cb1`), PUCT selection plus virtual loss (P1 + P2) takes **0.8–1.4 %** of batch time with the live Lc0 evaluator on DirectML. Its replay-mode upper bound, where evaluator cost is close to zero, is **≤ 3.8 %**. Amdahl's law therefore caps the end-to-end gain from making selection free at **1.014× (live) and 1.040× (upper bound)**. The chess layer (`play`, `status`, `legalMoveIds`) costs **8–68×** as much as selection. Under the plan's §6 criteria, the GPU-selection proof of concept is **abandoned as a performance project**. Milestone 3 proceeds as a **correctness-focused** GPU-resident descent that claims no speedup.

## 2. What was measured

| Item | Value |
|---|---|
| Code | `feat/milestone3-mcts-profiling` @ `b7104e927be8ce03867e827b3958b0dc6ab095f7`, clean at start and end. Base `b433cb1` (`origin/feat/batched-puct`, unmerged) is an ancestor |
| Harness | `scripts/bench-mcts.mjs` → `test/mcts-bench/batched.mcts-bench.ts`, `vitest.mcts-bench.config.ts` |
| Grid | roots `start`, `seeded-midgame` (seed 565, 20 plies) × B ∈ {16, 64} × 800 nodes × `pmcts-v4` (PMCTS v4 Table 1, unvisited value 0) = 4 configurations |
| Modes | Lc0 run: `live` (real evaluator) and `replay` (shared, SHA-pinned recording). Synthetic run: `replay` only |
| Evaluator | Lc0 `t1-256x10.onnx` (SHA-256 `6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea`); onnxruntime-node 1.31.1, DirectML, device 1 (RTX 5060 Laptop) |
| Schedule | 3 runs; one process per (run, tier) in rotated order; 3 warm-up + 10 timed repetitions per method; `gc()` before each repetition |
| Host | Intel Core Ultra 9 275HX, 24 logical CPUs, 31.5 GiB, Windows 10.0.26300; Node 24.22.3, Vitest 4.1.12, TypeScript 7.0.2, chess.js 1.4.0 |
| Power | AC-verified before and after all 12 processes; automatic AC standby disabled for the run and restored afterwards |

## 3. Integrity checks

- **Exit status.** All 12 processes exited 0, with 0 in-process failures and 0 replay correctness failures.
- **Recordings.**
  - Lc0: `478a4b7c…`, 2,149 entries.
  - Synthetic: `838128e8…`, 2,102 entries.
- **Live determinism.** Live correctness fingerprints were identical across all 6 Lc0 processes. They were recorded, not asserted.
- **Independent recomputation.** Recomputed from the 720 raw timed repetitions: Σ runBatch, Tier 1 overhead, loop coverage, F_core, T_g, the Tier 2/Tier 1 gather ratio, and every run median and spread. All match the reports exactly.
- **Timing partition.** gather + P4 + post = runBatch exactly in every repetition. Worst loop-coverage error is 0.12 %.
- **Matched workload.** Each (configuration, mode) timed one identical work shape in every process and method.

## 4. Definitions

All Tier 2 phase values are corrected for probe overhead and never clamped. Line numbers refer to `b7104e9`.

| Symbol | Definition | Source |
|---|---|---|
| P1, P2 | `selectPuctAction`, `applyVirtualLoss` | `test/mcts-bench/batched.mcts-bench.ts:440-455` |
| P3 / P3t | `play` + `status` / `terminalNode` + terminal backup | same |
| P4 | evaluator call | same |
| P5 / P6 / P7 | `readEvaluations` − P4 (`checkEvaluation`, incl. `legalMoveIds`) / `expandedNode` / post-evaluation `backupPath` | same; `src/mcts/evaluation.ts:65-71` |
| F_core | (P1 + P2) / Σ runBatch, same Tier 2 run | `:533` |
| F_core/T1 | P1 + P2 over Tier 1's unperturbed Σ runBatch, same run (the runner's printed column) | `scripts/bench-mcts.mjs:216` |
| F_extended | (P1 + P2 + P3t + P7) / Σ runBatch | `:534` |
| T_g | median over batches of per-batch corrected P1 + P2 (ms) | `:498`, `:512`, `:528` |
| chess/sel | (P3 + P5 + P6) / (P1 + P2) | `:535` |
| Tier 1 overhead | instrumented loop / plain loop − 1; ≤ 3 % in every run | `:662`; runner `:225` |
| Tier 2 validity | Tier 2 gather / Tier 1 gather − 1, same run and matched work; ≤ 10 % in every run | runner `:211`, `:228` |
| Spread flag | (max − min) / median of the 3 run medians > 10 % for Σ runBatch, F_core or T_g | runner `:244` |

## 5. Results (medians of 3 runs; [min–max] of run medians)

### 5.1 Live Lc0, DirectML

| Config | F_core/T1 | Amdahl limit | T_g ms/batch | chess/sel | Flags |
|---|---|---|---|---|---|
| start B16 | 0.83 % [0.80–0.87] | 1.008× | 0.58 | 8.0 | spread (T_g 10.7 %) |
| start B64 | 1.39 % [1.34–1.43] | 1.014× | 1.94 | 7.9 | Tier 1 4.5 % in run 1; spread (Σ runBatch 12 %) |
| seeded B16 | 0.89 % [0.79–0.90] | 1.009× | 1.01 | 22 | spread (Σ runBatch 17 %, F 12 %, T_g 12 %) |
| seeded B64 | 1.16 % [1.07–1.18] | 1.012× | 3.06 | 26 | **fully accepted** |

**Live phase shares (Tier 2):**
- P4 is 69–92 % of batch time; P3 is 6–29 %.
- P1 is 0.8–1.3 %, and P2, P5, P6 and P7 are each ≤ 0.2 %.

### 5.2 Replay (evaluator cost ≈ 0; upper bound on F only)

| Config | Lc0 replay F_core/T1 | Synthetic F_core/T1 | Lc0 replay flags | Synthetic flags |
|---|---|---|---|---|
| start B16 | 3.78 % | 3.38 % | Tier 2 invalid (run 0: 10.6 %); spread | Tier 2 invalid; spread |
| start B64 | 3.08 % | 3.61 % | Tier 1 3.01 % in run 1 | Tier 2 invalid (all runs) |
| seeded B16 | 2.69 % | 1.73 % | spread (F, T_g) | Tier 2 invalid (run 0) |
| seeded B64 | 2.31 % | 1.56 % | spread (F, T_g) | Tier 2 invalid (run 0); spread |

**Replay phase shares:**
- P3 + P5 are 93–97 % of runBatch.
- chess/sel is 25–42 (Lc0 replay) and 30–68 (synthetic). The synthetic values are Tier 2 phase numbers and are invalid as measurements; they are shown for orientation only.
- The synthetic Tier 1 numbers are valid.

## 6. Measurement limitations

1. **The DirectML batch-order artifact inflates live P4.**
   - Each benchmark process reuses one DirectML session across batch sizes, and the first call is the root's batch of 1.
   - Live P4 per call is 65 ms (B16) and 107 ms (B64). That matches the reused-session slow path documented in `docs/benchmarks/README.md` (57 ms at B16), not the fresh-session 8.5 ms and 19 ms.
   - Live F therefore **understates** F for a fixed-shape pipeline. The replay bound (§5.2) holds regardless.
2. **Chess work is hidden inside P4.**
   - `Lc0Evaluator` calls `state.legalMoves()` (`src/engine/lc0/evaluator.ts:52`). It also replays the full game history through chess.js for every leaf (`positionFens`, `src/engine/lc0/history.ts:16`).
   - `legalMoves()` is cached (`src/chess/state.ts:215-233`), so live P5 is about 5 ms where replay P5 is 540–1,040 ms.
   - Live chess/sel is therefore a **lower bound**.
3. **The lean CPU baseline (plan §4(b)) was deferred.** The criteria that depend on it were not evaluated.
4. **Grid and hardware.** The reduced grid omits B ∈ {1, 4}, 100 nodes and the C1 schedule. Only one machine and one ORT provider were used. No browser was measured.
5. **Flags.** Of the 16 (configuration, mode) cells across both reports, only live seeded B64 passes every check. The other flags are listed in §5. No threshold was changed.

## 7. Decision under plan §6

| §6 criterion | Result |
|---|---|
| Abandon if F_real < 10 % in every configuration | **Met:** live ≤ 1.4 %, upper bound ≤ 3.8 % |
| Abandon if T_g < 0.76 ms | Met at start B16 only (0.58 ms) |
| Abandon if P3 + P5 + P6 > P1 + P2 | **Met everywhere** (8–68×) |
| Abandon if the lean CPU gather brings F_real under 10 % | Not evaluated (baseline deferred); not needed |
| Proceed: F_real ≥ 20 %, T_g ≥ 2 ms, 3/3 processes, spread ≤ 10 % | **Not met** |

**Decision.**
- No GPU-selection speedup is claimed or pursued.
- The measured CPU bottlenecks are the chess layer and the evaluator's CPU work, made worse by non-fixed DirectML batch shapes. They are recorded for later work and are out of Milestone 3 Phase A's scope.
- Milestone 3 Phase A extends Milestone 2 from single-node selection to a **GPU-resident batched descent with virtual loss**, validated for exact equivalence with `BatchedMcts`. It is a correctness deliverable.

## 8. Artifacts (not tracked)

The raw reports, per-process files, recordings and logs are preserved in the ignored folder `artifacts/m3-step0/`, which `.gitignore` excludes, with a `SHA256SUMS` file. The original copies remain under `node_modules/.cache/pcz-mcts-bench/`.

| File | SHA-256 |
|---|---|
| `MILESTONE3_MCTS_REDUCED_LC0_DML_2026-11-27.json` (= `raw/2026-11-27T20-01-18-245Z/mcts-bench-report.json`) | `e7bce4ecbd8ec989126f35cebce7bcbc7fcdf5ebcb45f0f6f9ea443e79e30673` |
| `MILESTONE3_MCTS_REDUCED_SYNTHETIC_2026-11-27.json` (= `raw/2026-11-27T21-14-24-602Z/mcts-bench-report.json`) | `6b1314736b6ec9a214a52ce478f802db469add0724da9b5aa640a16e67610f3a` |
| `LC0_DML-2026-11-27.log` | `4f0646d7188f6cbb6c89f949948345ffdce830cb29ee5e80941df66ff2bddef0` |
| `SYNTHETIC-2026-11-27.log` | `f23265ff997e9c0c1e2cb3a7ca53fb623ef40b668c4b26153f338fd8b175562c` |

The model file is not tracked (`app/public/models/` is ignored).
