# Milestone 3 Phase B Evaluation: Live Lc0 Inference

**Result.** With real Lc0 inference, ParticleMcts runs complete, correct searches with both the CPU and the GPU particle selector.
- **Replay equivalence.** When both selectors replay the same recorded neural evaluations, the GPU-selected search is exactly equivalent to the CPU-selected search.
- **No acceleration.** GPU particle selection did not accelerate the search under the tested workloads.
  - In median, the GPU-selected search was slower in all six configurations: +0.9 % to +3.3 % in total time, and +0.8 % to +3.3 % in search-loop time.
  - Every configuration's paired range includes both positive and negative differences. No statistical significance test was performed.
- **Why.** CPU particle selection took at most about 0.1 % of a CPU-selected search (2.6–8.8 ms of 5.8–18.4 s). GPU selection replaces it with a host round trip of 1.7–2.6 ms per iteration, plus about 13–16 ms of selector setup per search.

**Only selection runs on the GPU.** Expansion, reweighting, deduplication, backup, policy and threshold computation, and chess rules all stay on the CPU, and inference runs through ONNX Runtime with DirectML (spec §1). This is not GPU execution of the whole PMCTS algorithm.

## 1. Experiment and provenance

| Item | Value |
|---|---|
| Results | `docs/benchmarks/MILESTONE3_PHASE_B_EVAL_2026-11-29.json`: all 180 raw timing records, 90 pairs, the validation and DirectML probe results. Also `.csv` (the runner's summary). Run stamp `2026-11-29T05-33-33-464Z`. The JSON's SHA-256 is `f2569aa1…565f`, unchanged by this analysis |
| Code | Production at `106308a` (Phase B). Phase A, production PMCTS and the app are unchanged. The tree was "dirty" only because of the three untracked harness files of §6. Their SHA-256 values and the Git fingerprint `2c152e57…` are identical at the start and end of the run |
| Model | `app/public/models/t1-256x10.onnx` (Lc0 T1-256x10), 80,896,290 bytes, pinned SHA-256 `6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea`. **It does not match the `models.json` manifest entry** (`ccb65b20…`; `matchesManifest: false`). This is the same validated local candidate used in Step 0 and Phase A |
| Inference | onnxruntime-node 1.31.1, DirectML device 1 (RTX 5060), with the Step 0 / Phase A session options |
| GPU selection | dawn.node on the NVIDIA GeForce RTX 5060 Laptop GPU (D3D12), the same GPU as inference |
| Host | Intel Core Ultra 9 275HX (24 logical CPUs), 31.5 GiB, Windows 10.0.26300, Node v24.22.3 |
| Power | AC-verified before and after each of the 5 processes; all 5 exited 0 |
| Workload | Roots `start` and `seeded-midgame` (the Phase A positions); seed 565. N ∈ {16, 64, 256} particles with 256, 64 and 16 iterations: a **nominal** 4,096 particle trajectories per search. PMCTS v4 parameters η = 1.5, c_visit = 50, c_scale = 0.1, D = 128 |
| Schedule | 1 DirectML probe process (8 s), 1 validation process (232 s), and 3 independent timing processes (838–861 s each). Each timing process ran 1 warm-up and 5 measured repetitions per (root, N). The CPU and GPU searches alternated order per repetition and run, with `gc()` before every search. That gives **15 samples per (root, N, selector) and 15 pairs per (root, N)** |

**Timing boundaries.** Session and WebGPU-device creation are excluded; they happen once per process.

| Measure | Covers |
|---|---|
| total | setup + loop (exact in every record) |
| setup | GPU only: `GpuParticleSelector.create` (pipeline, buffer allocation). Both: `ParticleMcts.create`, which includes the root evaluation and the first snapshot |
| loop | every `runIteration` |
| selector | the sum of host-observed `select()` latency. CPU: the traversal. GPU: dirty-node upload, dispatch, `mapAsync` readback and output decoding. **This is not kernel-only time.** Kernel-only time was not measured, because the production selector issues no timestamp queries |
| evaluator | each `Lc0Evaluator.evaluate` call, including the root call: encoding, the ORT call, priors |
| ORT network | each `Lc0Network.run` call (the ORT `session.run`), including the root call. It is measured inside the evaluator |
| evaluator outside ORT | evaluator − ORT network, computed **per record** and then aggregated |
| other loop | loop − selector − (evaluator − root call): expansion (`play`, `status`), reweighting, deduplication, backup, policy and threshold refresh, and trace construction. It is derived by subtraction, not measured |

**Aggregation.** Each cell below is the median, with the min–max, of 15 samples. Medians are not additive, so the columns do not sum. Overheads are **medians of 15 paired ratios**: a GPU search is divided by the CPU search of the same process, repetition, root and N, which share one inference session.

## 2. DirectML batch shape, and why network calls are padded

A DirectML session is fast only for the first batch size it runs (`docs/benchmarks/README.md`). PMCTS calls the evaluator with k ≤ N unique leaves, where k varies per iteration. The probe confirmed the effect at the Phase B sizes. Each value is the median of 5 timed calls on a fresh session warmed at N, after one discarded call:

| Session warmed at | Call at N | N/2 | N/4 | 1 |
|---|---|---|---|---|
| 16 | **8.4 ms** | 47.5 (size 8) | 45.8 (size 4) | 47.3 |
| 64 | **21.3 ms** | 56.1 (size 32) | 49.0 (size 16) | 55.2 |
| 256 | **77.2 ms** | 81.0 (size 128) | 58.8 (size 64) | 47.6 |

The harness therefore pads every network call to the warmed size N with zero planes (`--shape padded`) and discards the padded outputs. The evaluator still returns exactly k results. This wrapper lives only in the harness; the inference code is unchanged.

**Consequences:**
- Network slots exceed evaluated positions (§4). The root evaluation (1 position) is also padded to N, which puts about 77 ms of root inference into setup at N = 256, for both selectors.
- At N = 256, the probe shows padding is not faster than the slow path for small k (47.6 ms at size 1 against 77.2 ms at 256). The mean loop batch there was 190–213, where padding costs about the same as the slow path.
- Padding is applied identically to the CPU- and GPU-selected searches, so both selectors are compared under the same padded-inference protocol.

## 3. Correctness

### 3.1 Validation process (live inference, full 4,096-trajectory budget): PASSED, 0 problems

For every (root, N), the validation process ran:
- a live CPU-selected search, which also recorded every evaluation;
- a live GPU-selected search;
- a CPU-selected replay and a GPU-selected replay of the recorded table.

**Every search was checked for:**
- `assertIterationTrace` and `assertParticleTree` after every iteration;
- N particles per iteration, 1 ≤ survivors ≤ N, created nodes = unique leaf edges, node count = 1 + created ≤ N·M + 1;
- finite weights, ν and ESS;
- v ∈ [−1, 1], M ≥ 1, and terminal nodes holding exactly their ±1/0 value;
- evaluator inputs: nonterminal, distinct, ≤ N per call, the root alone first, then one call per iteration with evaluated leaves, sized as the trace;
- a legal root move, a finite root value, π_search and π̄ each summing to 1 within 1e-9, root priors summing to 1;
- `runIteration` past the budget throwing `budget-exhausted`;
- GPU cleanup: `select()` after `destroy()` throws `disposed`.

| Config | Recorded states | CPU replay = recording | GPU replay = recording | Live CPU vs live GPU (observed) | Live move |
|---|---|---|---|---|---|
| start N16 M256 | 4,063 | yes | yes | identical | g1f3 |
| start N64 M64 | 3,940 | yes | yes | identical | d2d4 |
| start N256 M16 | 3,416 | yes | yes | identical | d2d4 |
| seeded-midgame N16 M256 | 3,992 | yes | yes | identical | h1g1 |
| seeded-midgame N64 M64 | 3,792 | yes | yes | identical | h1g1 |
| seeded-midgame N256 M16 | 3,040 | yes | yes | identical | h1g1 |

The six configurations recorded 22,243 states in total.

**Two different kinds of evidence:**
- **Recorded-inference replay equivalence (asserted).** The CPU-selected and GPU-selected replays of one recorded evaluation table are **bit-identical** to the recording: `describe()`, every per-iteration trace (paths, weights, survivors, backups), `rootOutput()` and the evaluator call sequence, all compared with `Object.is` on every number. This is the correctness result.
- **Agreement between independent live runs (observed, not assumed).** The separate live CPU and live GPU searches also came out identical in all six configurations. In the timing processes, all 30 searches of each (root, N) had identical workload counters and evaluator batch sequences. All 90 pairs had the same move, root value and top-5 root statistics. So DirectML returned reproducible outputs at a fixed padded shape in this run. This is an observation, not a guarantee, and the correctness claim does not rely on it.

**Terminal handling.** Terminal endings occurred live only on the seeded midgame (§4), and every terminal node's exact value was preserved. The start position produced no terminal states within 4,096 trajectories. Exhaustive terminal coverage remains PB-TERM-1 and PB-SIGN-1/2.

### 3.2 Independent verification of the stored aggregates

`scripts/plot-phase-b-eval.py` recomputes every statistic from the 180 raw records. A separate check also recomputed the runner's stored `summary` and `paired` sections.
- Every median, minimum and maximum agrees exactly, with 0 mismatches.
- Every record has 0 problems, and every pairing is unique (90 pairs).
- These identities hold in all 180 records:
  - surviving + duplicate trajectories = 4,096
  - created nodes = unique evaluated + created terminal nodes
  - Σ evaluator batch sizes = unique evaluated + 1
  - total = setup + loop
  - node count = 1 + created
  - network slots = calls × N
  - calls = 1 + iterations − iterations without a call

## 4. Workload accounting

**Equal particle budgets are not equal inference workloads.** Every search simulates 4,096 nominal particle trajectories. The number of positions actually sent to the network depends on N, because particles that end on the same edge are merged.

| Root | N | Unique leaves evaluated | Duplicate trajectories | Terminal-ending trajectories | New terminal nodes | Evaluator calls (incl. root) | Loop batch mean (min–max) | Network slots (padded) | Slot utilization |
|---|---|---|---|---|---|---|---|---|---|
| start | 16 | 4,062 | 34 | 0 | 0 | 257 | 15.9 (10–16) | 4,112 | 98.8 % |
| start | 64 | 3,939 | 157 | 0 | 0 | 65 | 61.5 (16–64) | 4,160 | 94.7 % |
| start | 256 | 3,415 | 681 | 0 | 0 | 17 | 213.4 (19–251) | 4,352 | 78.5 % |
| seeded-midgame | 16 | 3,991 | 67 | 35 | 9 | 257 | 15.6 (9–16) | 4,112 | 97.1 % |
| seeded-midgame | 64 | 3,791 | 281 | 17 | 8 | 65 | 59.2 (21–64) | 4,160 | 91.2 % |
| seeded-midgame | 256 | 3,039 | 1,049 | 7 | 3 | 17 | 189.9 (36–244) | 4,352 | 69.9 % |

The values are identical in all 30 searches per row, CPU and GPU alike. Slot utilization = (unique evaluated + root) / slots.

### 4.1 Counter definitions, and why unique + duplicate + terminal ≠ 4,096

On the seeded midgame, unique evaluated + duplicate trajectories + terminal-ending trajectories falls short of 4,096 by 3, 7 and 1 at N = 16, 64 and 256. The three counters are neither mutually exclusive nor exhaustive. In the harness (`test/phase-b-eval/live.eval.ts`, reading `IterationTrace` from `src/pmcts/particle.ts`), summed over iterations:

| Counter | Definition | Unit |
|---|---|---|
| `duplicateTrajectories` | N − survivors after deduplication by final edge (Alg. 2 step 11) | particles, any end kind |
| `terminalTrajectories` | particles whose walk ended at a terminal node that **already existed** (`end === 'terminal'`) | particles, **duplicates included** |
| `uniqueEvaluated` | states sent to the evaluator in the loop | unique **nonterminal** new leaves |
| `createdTerminalNodes` | unique new leaves whose position is terminal: created, never evaluated, `end === 'leaf'` | nodes |

Survivors partition into unique leaf edges (= created nodes = unique evaluated + created terminal) and unique terminal-ending edges (T_s = survivors − created nodes). Since 4,096 = survivors + duplicates, the exact identity is:

**4,096 − (unique evaluated + duplicates + terminal-ending) = created terminal nodes − (terminal-ending trajectories − T_s)**

In words:
- A newly created terminal leaf is counted in none of the three terms.
- A duplicate particle that ends at an existing terminal is counted twice, in both duplicates and terminal-ending trajectories.

| seeded-midgame N | Created terminal | Terminal-ending | T_s | Terminal duplicates | Shortfall |
|---|---|---|---|---|---|
| 16 | 9 | 35 | 29 | 6 | 9 − 6 = **3** |
| 64 | 8 | 17 | 16 | 1 | 8 − 1 = **7** |
| 256 | 3 | 7 | 5 | 2 | 3 − 2 = **1** |

The identity holds exactly in all 180 records; on the start position every term is 0. **This is a definitional overlap of the harness counters, not a correctness or instrumentation defect.** Production semantics agree with spec §2: new terminal leaves are created without evaluation (step 3), and terminal-end particles are deduplicated like any other (step 5). Because of this overlap, no stacked particle-accounting figure is drawn.

## 5. Timing results

Medians of 15 searches, with the min–max of total time in parentheses. All times are in ms; the GPU's setup includes its selector-setup median, shown in brackets.

| Root | N | Selector | Total | Setup | Loop | Selector Σ | Evaluator | ORT network | Evaluator outside ORT | Other loop | Trajectories/s | Unique evals/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 16 | CPU | 8,500 (7,892–9,168) | 11.8 | 8,489 | 6.9 | 6,977 | 2,913 | 4,067 | 1,492 | 482 | 478 |
| start | 16 | GPU | 8,797 (8,034–9,270) | 27.2 [15.3] | 8,768 | 431.6 | 6,857 | 2,887 | 3,967 | 1,446 | 466 | 462 |
| start | 64 | CPU | 6,804 (6,493–7,379) | 21.9 | 6,782 | 4.4 | 5,500 | 1,380 | 4,138 | 1,309 | 602 | 579 |
| start | 64 | GPU | 7,176 (6,610–7,517) | 39.9 [15.8] | 7,134 | 129.7 | 5,619 | 1,395 | 4,186 | 1,415 | 571 | 549 |
| start | 256 | CPU | 5,806 (5,469–6,102) | 79.5 | 5,728 | 2.6 | 4,781 | 1,315 | 3,477 | 1,013 | 706 | 588 |
| start | 256 | GPU | 5,809 (5,607–6,197) | 91.8 [15.0] | 5,717 | 40.8 | 4,790 | 1,304 | 3,472 | 997 | 705 | 588 |
| seeded-midgame | 16 | CPU | 18,440 (17,457–20,253) | 13.3 | 18,424 | 8.8 | 12,230 | 2,818 | 9,290 | 6,153 | 222 | 216 |
| seeded-midgame | 16 | GPU | 19,088 (17,866–20,886) | 27.6 [14.9] | 19,062 | 437.8 | 12,365 | 2,786 | 9,544 | 6,201 | 215 | 209 |
| seeded-midgame | 64 | CPU | 16,452 (15,401–17,801) | 22.3 | 16,426 | 5.4 | 10,686 | 1,332 | 9,354 | 5,760 | 249 | 230 |
| seeded-midgame | 64 | GPU | 16,958 (15,545–17,534) | 34.7 [13.3] | 16,916 | 133.3 | 10,763 | 1,335 | 9,386 | 5,947 | 242 | 224 |
| seeded-midgame | 256 | CPU | 13,012 (12,570–14,609) | 81.8 | 12,924 | 4.1 | 8,559 | 1,341 | 7,254 | 4,352 | 315 | 234 |
| seeded-midgame | 256 | GPU | 13,254 (11,798–15,346) | 93.6 [15.0] | 13,155 | 34.1 | 8,661 | 1,309 | 7,321 | 4,532 | 309 | 229 |

**Run-median spread of total time,** (max − min)/median of the three per-run medians: 1.4 %–9.2 %. All values are in the plotted-values JSON.

**Selector latency per iteration (median):**

| Root | Selector | N = 16 | N = 64 | N = 256 |
|---|---|---|---|---|
| start | CPU | 0.027 ms | 0.069 ms | 0.159 ms |
| start | GPU (host-observed) | 1.69 ms | 2.03 ms | 2.55 ms |
| seeded-midgame | CPU | 0.034 ms | 0.084 ms | 0.259 ms |
| seeded-midgame | GPU (host-observed) | 1.71 ms | 2.08 ms | 2.13 ms |

**Throughput has two different denominators.** *Trajectories/s* counts nominal particle trajectories (4,096 per search). *Unique evals/s* counts unique nonterminal leaves evaluated (3,039–4,062 per search). At N = 256 the two differ by up to 35 %, because deduplication removes 17–26 % of the trajectories before inference.

**Evaluator time vs ORT network time.**
- The ORT network call accounts for only about 8–34 % of total search time (median ORT time over median total time, CPU-selected). Evaluator time outside ORT is the larger part of evaluator time in every configuration. Its per-record median share of evaluator time is 0.58 (start, N = 16), 0.73–0.75 (start, N = 64 and 256) and 0.77–0.88 (seeded midgame).
- That outside-ORT time covers `encodeClassical112(positionFens(state))`, including the history replay noted in Step 0 and Phase A, plus prior extraction, the harness's padding copy and output slicing, and async scheduling. **These parts were not instrumented separately, so the time is not attributed to encoding alone.** The seeded midgame's longer game history is consistent with its larger outside-ORT time, but that was not measured.
- Other-loop time, the CPU-side PMCTS bookkeeping and chess rules, is 1.0–1.5 s on the start position and 4.4–6.2 s on the seeded midgame. It too was not decomposed.

### 5.1 GPU-selection effect: paired GPU/CPU (median of 15 pairs, with min–max)

| Root | N | Total overhead | Loop overhead | Total range | Loop range | GPU slower (total / loop) | Selector Δ ms | Setup Δ ms | Evaluator Δ ms |
|---|---|---|---|---|---|---|---|---|---|
| start | 16 | **+3.16 %** | +2.96 % | −1.55 to +10.24 % | −1.73 to +10.08 % | 14/15, 13/15 | +424.5 (+324 to +474) | +15.1 | −125 (−382 to +349) |
| start | 64 | **+1.86 %** | +1.67 % | −2.00 to +10.49 % | −2.30 to +10.34 % | 12/15, 11/15 | +125.5 (+116 to +148) | +17.7 | −89 (−281 to +398) |
| start | 256 | **+1.31 %** | +1.11 % | −7.05 to +6.27 % | −7.39 to +6.43 % | 8/15, 8/15 | +38.2 (+31 to +43) | +12.8 | +19 (−387 to +228) |
| seeded-midgame | 16 | **+3.28 %** | +3.28 % | −1.41 to +8.30 % | −1.48 to +8.21 % | 14/15, 14/15 | +429.0 (+387 to +463) | +14.1 | +102 (−358 to +711) |
| seeded-midgame | 64 | **+2.02 %** | +1.95 % | −6.49 to +7.84 % | −6.57 to +8.20 % | 12/15, 12/15 | +127.7 (+109 to +148) | +12.5 | −60 (−917 to +685) |
| seeded-midgame | 256 | **+0.93 %** | +0.83 % | −6.14 to +7.94 % | −6.29 to +7.90 % | 9/15, 9/15 | +29.9 (+26 to +46) | +11.8 | +36 (−568 to +567) |

These values agree, to the third decimal, with the independently computed table supplied with the results.

**Paired median ratios are not ratios of medians.** For example, the ratio of the GPU and CPU *median totals* gives +5.47 % at start N = 64 (paired: +1.86 %) and +0.06 % at start N = 256 (paired: +1.31 %). Only the paired values are reported as overheads.

**Reading:**
- **Consistent cost.** The only consistent difference between the two selectors is the selector itself.
  - The added selector time is tightly bounded in every pair: about +30 to +474 ms per search. It scales with the number of iterations, about 1.7–2.6 ms per GPU round trip against 0.03–0.26 ms on the CPU.
  - Setup adds about 12–18 ms per search for GPU selector creation.
- **Noise.** Evaluator time varies by several hundred ms between repetitions, in both directions. That variation dominates the paired ranges at N = 64 and 256, where the selector cost is smallest.
- **Overhead shrinks with N, but GPU selection never pays for itself.** The median overhead falls as N grows (fewer iterations, so fewer round trips). At no tested N does GPU selection reduce median end-to-end search latency, because the CPU traversal it replaces costs at most 8.8 ms per search.
- **Conclusion.** These measurements support no acceleration claim for GPU particle selection. They are consistent with Step 0 and Phase A: tree traversal is a negligible fraction of live search time, and evaluator and CPU bookkeeping time dominate.

## 6. Figures

In `docs/benchmarks/figures/`, each as PNG and SVG. Every plotted number, with its min–max, is in `phase-b-eval-plotted-values.json`. The figures are generated by `scripts/plot-phase-b-eval.py` from the raw records; the source JSON is only read.

| File | Shows |
|---|---|
| `phase-b-eval-latency` | Median total time per search, CPU vs GPU selection, per N. One panel per root, both on the same y-axis |
| `phase-b-eval-gpu-overhead` | Median of 15 paired GPU/CPU − 1 ratios, total and search loop, per configuration. Positive means GPU is slower |
| `phase-b-eval-unique-leaves` | Unique nonterminal leaves evaluated per search vs N, against a dashed line at the nominal 4,096-trajectory budget. Both panels share a y-axis |
| `phase-b-eval-selector-latency` | Cumulative selector latency per search. GPU is labelled host-observed (upload, dispatch, readback, decode), not kernel time. Both panels share a y-axis |

**Style.** Colors follow Phase A: orange for CPU, aqua for GPU (Phase A's CPU BatchedMcts and GPU-descent slots), and blue for the selector-independent workload. Orange and aqua are below 3:1 contrast on white, so every bar carries a direct value label.

**Captions** state the model and its hash, the hardware, the nominal budget and the sample count (15 = 3 processes × 5 repetitions). The figures show no error bars; ranges are in §5 and in the plotted-values JSON.

## 7. Limitations

- **Hardware and settings.** One machine and one GPU (RTX 5060), shared by DirectML inference and WebGPU selection. One model, one seed, two positions, and one nominal budget of 4,096 trajectories.
- **Kernel-only GPU time was not measured.** All GPU selector numbers are host-observed `select()` latency.
- **Padded inference.** Every network call runs at N slots: 69.9–98.8 % slot utilization (§4), and the root evaluation is padded too. Absolute evaluator times therefore include padded work, equally for both selectors. `--shape exact` is the unpadded alternative and was not run.
- **Unattributed time.** Evaluator time outside ORT and the other-loop time are not decomposed. In particular, encoding is not separated from prior extraction, padding copies or scheduling.
- **Per-search setup.** GPU selector setup is repeated for every search, and the first `select()` uploads the whole tree. A long-lived selector would amortize this; that is not implemented and not claimed.
- **No statistical significance test** was performed. Ranges are reported as measured.
- **Not measured:** browser execution, other inference providers, other adapters (for example Intel Graphics), larger budgets, and playing strength. No playing-strength or speedup claim is made.
- **Live terminal coverage is sparse:** 7–35 terminal-ending trajectories per seeded-midgame search, and none on the start position.

## 8. Files and reproduction

**Harness** (new files; no production, Phase A, test or app file changed):
- `test/phase-b-eval/live.eval.ts`
- `vitest.phase-b-eval.config.ts`
- `scripts/eval-phase-b.mjs`

**Analysis:** `scripts/plot-phase-b-eval.py`, which writes the figures and `phase-b-eval-plotted-values.json`.

```powershell
node scripts/eval-phase-b.mjs --smoke --trajectories 256                  # every code path, tiny budget (not a benchmark)
node scripts/eval-phase-b.mjs --runs 3 --reps 5 --warmup 1 --out docs/benchmarks/<new-file>.json   # about 47 min on this machine; never overwrites
python scripts/plot-phase-b-eval.py docs/benchmarks/MILESTONE3_PHASE_B_EVAL_2026-11-29.json        # matplotlib (scripts/requirements-plots.txt)
```
