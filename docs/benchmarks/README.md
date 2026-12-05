# Benchmark reports

Two independent sets of reports: GPU PUCT selection (`npm run bench:gpu-select`) and full-network inference (`npm run bench:inference`).

The specs, scripts, commands and tests cited below were removed in the refactor. They are still in the history at commit `2ba2975`: read one with `git show 2ba2975:<path>`.

## GPU PUCT selection


Raw JSON reports of `npm run bench:gpu-select` (`docs/MILESTONE2_GPU_SELECTION_SPEC.md` §10, §15). Each report is kept unchanged once saved. The runner refuses an `--out` path that already exists when it starts, and, since spec §15.10, its final copy also never replaces an existing file. Reports produced after §15.10 also record Git provenance (`git`: HEAD, dirty state and a working-tree fingerprint). The two reports below predate it and have no `git` field.

| File | Date | Power | Methodology | Status |
|---|---|---|---|---|
| `MILESTONE2_GPU_SELECT_BENCH_AC.json` | 2026-11-15 | **AC-verified** for both adapters: Windows `PowerLineStatus` Online before and after each adapter's run. Power scheme Balanced; GPU clocks not pinned or recorded during timing | CPU reference and lean CPU baselines; seeded rotated measurement order; per-adapter power record (spec §15.7) | **Primary.** Results and findings in spec §15.8 |
| `MILESTONE2_GPU_SELECT_BENCH.json` | 2026-11-12 | **Battery.** One reading at the end of the run: `Win32_Battery.BatteryStatus = 1`. The AC line status was not recorded | CPU reference baseline only; fixed measurement order; no per-adapter power record (spec §15.1) | Retained unchanged for reference; superseded by the AC report |

**Headline (AC report).** GPU end-to-end selection is faster than the Stage 1 reference CPU loop from B = 256 on: 2.6–4.9× there, and 19.8–44.7× at B = 65536. It is slower than the lean CPU baseline at every measured batch size; at B = 65536, lean is 1.08–2.15× faster. Serialization, upload, kernel-only, GPU end-to-end and one-shot timings are reported separately in spec §15.8.

**The two reports are not a controlled comparison.** They differ in power source and also in Node patch release, methodology, date and thermal state, and neither pinned or recorded GPU clocks during timing. Differences between them are not attributed to AC power alone (spec §15.8).

All reports measure **selection only**: one PUCT selection step on immutable snapshots. None measures MCTS, or claims a full-search or full-engine speedup or a PMCTS result.

## Inference


Raw JSON reports of `npm run bench:inference` (`scripts/bench-inference.mjs`): full-network ONNX Runtime inference of the Lc0 T1 256x10 model in **Node** (onnxruntime-node 1.31.1). These are not the browser app's onnxruntime-web paths, and no browser result is claimed. Reports are kept unchanged once saved, and the runner refuses to overwrite an existing file.

| File | Date | Runs | Status |
|---|---|---|---|
| `MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.json` / `.md` | 2026-11-17 | 3 per configuration | **Current headline result.** CPU 4/8/16 threads, DirectML Intel, DirectML NVIDIA, Node WebGPU NVIDIA; B = 1–128; fresh process and session per batch size. All 48 cells valid |
| `MILESTONE2_INFERENCE_DML_DIAGNOSTIC_2026-11-17.json` / `.md` | 2026-11-17 | 3 per variant | DirectML NVIDIA batch-order diagnostic (B = 1, 2, 4, 16). Explains why the original report's DirectML numbers are wrong |
| `MILESTONE2_INFERENCE_BENCH_2026-11-17.json` | 2026-11-17 | 1 per configuration | **Superseded** preliminary single run, kept for provenance. Its **DirectML B ≥ 2 results (Intel and NVIDIA) are invalid**: they are batch-order artifacts (see below), 1.3–9.2× slower than the repeated medians. Its headline, **"WebGPU NVIDIA is the fastest backend at 1,955 positions/s (B = 64)", is superseded.** DirectML NVIDIA is faster at every B ≥ 2, and the repeated WebGPU B = 64 median is 1,868/s. Its CPU (8 threads) and WebGPU values fall within or near the repeated runs' ranges but are single measurements with no spread. Its 24-thread CPU configuration is not a baseline. Produced by the scripts in commit ec1a43b (`git.dirty` is true because they were not yet committed when it ran) |

### What is measured

These reports measure ONNX Runtime's existing batched inference across execution providers. Batch size B is the leading dimension of one `[B, 112, 8, 8]` input tensor, filled by tiling eight fixed, pre-encoded positions (three lc0 reference positions and five seeded random-play positions). They do not measure:

- **Custom WGSL neural inference.** All GPU work is done by the DirectML and WebGPU execution providers' own kernels, and this repository contains no WGSL.
- **MCTS leaf-evaluation batching.** No search runs, and no scheduler collects leaves from a tree into batches. The results show what one ONNX Runtime call costs at each B, not search throughput or the latency of an integrated search pipeline.

### Corrected results (repeated runs)

Median of the 3 run medians of `await session.run(feeds)`, ± half the min–max range of the run medians, and positions per second. B = 2 and 4 are in `MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.md`; per-run medians, pooled p10/p90, first-run latency and raw samples are in the JSON.

| B | CPU 4 threads | CPU 8 threads | CPU 16 threads | DirectML Intel | DirectML NVIDIA | WebGPU NVIDIA |
|---|---|---|---|---|---|---|
| 1 | 7.34 ms ±11% · 136/s | 6.55 ms ±7% · 153/s | 5.67 ms ±7% · 176/s | 12.61 ms ±2% · 79/s | 5.32 ms ±13% · 188/s | 7.17 ms ±5% · 139/s |
| 8 | 38.63 ms ±7% · 207/s | 25.50 ms ±2% · 314/s | 22.35 ms ±5% · 358/s | 21.94 ms ±9% · 365/s | 6.60 ms ±2% · 1,213/s | 9.14 ms ±1% · 875/s |
| 16 | 78.62 ms ±14% · 204/s | 51.60 ms ±4% · 310/s | 36.81 ms ±3% · 435/s | 33.75 ms ±1% · 474/s | 8.54 ms ±2% · 1,874/s | 12.05 ms ±3% · 1,327/s |
| 32 | 156.83 ms ±9% · 204/s | 96.29 ms ±8% · 332/s | 69.47 ms ±3% · 461/s | 60.97 ms ±7% · 525/s | 12.31 ms ±2% · 2,599/s | 18.75 ms ±3% · 1,706/s |
| 64 | 326.04 ms ±2% · 196/s | 204.98 ms ±3% · 312/s | 156.12 ms ±3% · 410/s | 113.21 ms ±1% · 565/s | 18.96 ms ±1% · 3,375/s | 34.26 ms ±4% · 1,868/s |
| 128 | 657.23 ms ±2% · 195/s | 430.80 ms ±4% · 297/s | 335.85 ms ±2% · 381/s | 222.96 ms ±4% · 574/s | 35.23 ms ±3% · 3,633/s | 72.04 ms ±3% · 1,777/s |

- **Peak throughput:** DirectML NVIDIA reaches about 3,630 positions/s at B = 128. That is about 1.9× the Node WebGPU NVIDIA peak (about 1,870/s at B = 64) and about 7.9× the best CPU result (461/s, 16 threads, B = 32).
- **At B = 1 there is no clear winner.** DirectML NVIDIA (5.32 ms ±13%) and CPU with 16 threads (5.67 ms ±7%) overlap within run-to-run spread.

### Methodology

- **A fresh process and ONNX Runtime session for every (run, configuration, batch size).** This avoids the DirectML artifact described below. It also means no session is warmed by another batch size for any provider.
- **Order:** run *r* rotates the configuration order by 2*r* (the rule and the actual order are recorded in `method.runOrder`). Each (run, configuration) shuffles the batch-size order with a seeded generator (seed 20261117; per-run seeds recorded).
- **Schedule:** 20 warmup and 50 timed runs for B ≤ 16; 10 and 30 for B ≥ 32. One call in flight. Each sample includes input upload, GPU completion and output readback. Samples exclude model loading, session creation, input encoding, policy softmax and search.
- **Correctness:** every batch size checks its first and last outputs against the batch-1 outputs of the CPU reference configuration, element by element, with Lc0's cross-backend tolerance, |a − b| ≤ max(1e-4 · max(|a|, |b|), 1e-5). All 288 checks in the repeated run passed. The reference is the first CPU configuration the runner gates: `node-cpu-t4` (4 threads) in the repeated run and `node-cpu-t8` (8 threads) in the DirectML diagnostic, as recorded in each report's `method.reference`.
- **Validity:** every timing process confirms the model sha256, identical input planes, the expected GPU adapter (from Windows GPU performance counters), and AC power before and after. A cell is valid only if all 3 runs are.
- **Aggregation:** the median of the per-run medians, with spread = (max − min) / median of the run medians. Positions/s = 1000 · B / that median. Raw samples are preserved in the JSON.

### DirectML batch-order artifact

A DirectML session is fast only for the first batch size it runs. In the diagnostic (median of 3 repeat medians, with the fastest–slowest repeat median in parentheses, ms):

| Variant | B = 1 | B = 2 | B = 4 | B = 16 |
|---|---|---|---|---|
| Ascending reuse: one session, batch sizes 1 → 2 → 4 → 16 | **5.06** (4.75–5.09) | 39.51 (38.22–39.51) | 47.04 (46.58–54.46) | 57.08 (42.37–57.71) |
| Descending reuse: one session, batch sizes 16 → 4 → 2 → 1 | 47.97 (45.04–59.68) | 47.77 (47.55–55.75) | 45.32 (43.41–48.10) | **7.40** (7.19–8.01) |
| Fresh session per batch size: a fresh process and session for each batch size (the headline method) | 4.53 (4.43–5.81) | 4.98 (4.61–5.84) | 5.39 (4.88–5.50) | 7.95 (7.28–8.13) |
| Fresh per batch size + `freeDimensionOverrides { batch: B }` | 4.96 (4.48–5.12) | 5.88 (4.64–5.90) | 5.09 (5.06–5.74) | 8.09 (7.90–8.20) |

The ranges do not overlap: every reused-session repeat after the session's first batch size (38.22 ms or slower) is far slower than every fresh-session repeat (8.13 ms or faster).

The original single-run report used one session per configuration with ascending batch sizes, so its DirectML B ≥ 2 values measured this effect, not the provider's throughput. `freeDimensionOverrides` has no observable effect through onnxruntime-node: the session input shape stays `["batch", 112, 8, 8]` and all 12 runs at a different batch size were accepted.

### Disclosed conditions and limitations

- **Model:** the validated local candidate `app/public/models/t1-256x10.onnx`, sha256 `6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea` (80,896,290 bytes). It passes `test/engine/lc0/reference.test.ts` but is **not** the `models.json` entry (`ccb65b20…`, 80,896,300 bytes).
- **Node, not browser:** onnxruntime-node CPU, DirectML and WebGPU providers. The app runs onnxruntime-web (wasm with at most 4 threads, and browser WebGPU), which was not measured. Node WebGPU picks the adapter automatically (high-performance, always the NVIDIA GPU here), so there is no Node WebGPU Intel configuration.
- **Two CPU-placed shape operators:** both GPU providers keep `Slice (/attn_body/batch)` and `Concat (/attn_body/pos_encoding_shape)` on ONNX Runtime's CPU provider. GPU timings include them, and no configuration is fully GPU-resident. Strict no-CPU-fallback mode refuses both GPU providers because of these nodes.
- **Power and clocks:** Windows Balanced power plan, AC power verified before and after every timing process (battery at 100%). GPU clocks were **not pinned**. NVIDIA clocks were sampled every 250 ms (`gpuClocks` in each process record); the per-process median SM clock ranged from about 180 to 1,800 MHz, because the GPU idles between short runs. Intel GPU clocks were not recorded.
- **Scope:** 3 runs on one laptop (Intel Core Ultra 9 275HX, NVIDIA GeForce RTX 5060 Laptop GPU with driver 32.0.15.9608, Intel Graphics with driver 32.0.101.8860, Windows 11 26200, Node 24.22.3). Spread is run-to-run, not machine-to-machine.
- **Sanitized model path:** before publication, `model.path` in all three reports was changed from the local absolute path to the repository-relative `app/public/models/t1-256x10.onnx`. That is the only edit to runner output: the model sha256, script hashes, raw samples, statistics, checks and all other metadata are as generated. Later runner versions record the relative path themselves.

### Provenance

Each report records the git revision and the sha256 of `scripts/bench-inference.mjs`, `scripts/inference-support.mjs`, `scripts/probe-inference.mjs`, `package.json` and `package-lock.json` as they were on disk when it ran. The two repeated/diagnostic reports ran from uncommitted scripts on top of the commit recorded as `git.head` 4fb214d (`git.dirty` is true). That was its local ID before the history was rewritten for publication to sanitize `model.path`; it is now **bc19ec1**, whose files differ from the original 4fb214d only in the sanitized path line of the original report. Those exact scripts were then committed unchanged as **727a9a9**, and the reports as **61bae0b**. Commit 764219c changed the scripts afterwards (a diagnostic label and the recorded model path), so the current scripts no longer match the recorded hashes.

To verify, hash the committed bytes rather than a working copy: Git's `core.autocrlf` rewrites line endings on Windows checkouts.

```sh
git show 727a9a9:scripts/bench-inference.mjs   | sha256sum   # 179bb5d7… (recorded)
git show 727a9a9:scripts/inference-support.mjs | sha256sum   # 748ad736… (recorded)
git show 727a9a9:scripts/probe-inference.mjs   | sha256sum   # 95c288c5… (recorded)
```

`package.json` and `package-lock.json` were recorded as CRLF working-copy bytes (1768bd1b…, b9b1ec6a…). `git show 727a9a9:package.json | sed 's/$/\r/' | sha256sum` reproduces them.

## Figures

Presentation figures (16:9, PNG at 2400 × 1350 and SVG) in `figures/`, drawn by `scripts/plot-benchmarks.py` only from the committed reports. Every plotted value is also written to a manifest beside the figures (`figures/inference-plotted-values.json`, `figures/puct-plotted-values.json`), together with the sha256 of each source report. Each figure's footer states only how its points are aggregated, its scope and its source; the methodology below and above is not repeated on the figures. "NVIDIA GPU" in the legends is the RTX 5060 Laptop GPU, and the CPU is the Core Ultra 9 275HX (see **Scope** below).

| Figure | What it shows | Source report |
|---|---|---|
| ![Inference throughput](figures/inference-throughput.png) `figures/inference-throughput.{png,svg}` | Full-network Lc0 inference, positions/s vs batch size (B = 1–128) for DirectML NVIDIA, Node WebGPU NVIDIA and CPU with 16 threads | `MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.json` |
| ![Inference latency](figures/inference-latency.png) `figures/inference-latency.{png,svg}` | The same runs as time per batch (log scale, labelled ticks) | `MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.json` |
| ![DirectML session reuse](figures/dml-session-reuse.png) `figures/dml-session-reuse.{png,svg}` | DirectML NVIDIA at B = 1, 2, 4, 16 for the first three variants in the batch-order table above (ascending reuse, descending reuse, fresh session per batch size). "First in session" marks the batch size each reused session ran first | `MILESTONE2_INFERENCE_DML_DIAGNOSTIC_2026-11-17.json` |
| ![PUCT selection](figures/puct-selection.png) `figures/puct-selection.{png,svg}` | WebGPU PUCT **tree selection** (not inference) on the NVIDIA GPU vs the reference and lean CPU baselines, workloads W1 and W2, B = 1–65,536 | PR #5's `MILESTONE2_GPU_SELECT_BENCH_AC.json` at commit 40ffeaf |

Points and bars are medians: the median of 3 independent run medians for inference, the median of 3 repeat medians for the diagnostic, and the median of a single AC-verified run for PUCT selection. The figures draw no error bars, but the measurements do vary:

- **Inference:** the run-to-run spread of each cell is in the corrected-results table above (± half the min–max range of the run medians), and the min and max run medians are in the JSON report and in `figures/inference-plotted-values.json`. Most spreads are a few percent; the largest among the plotted configurations is ±13% (DirectML NVIDIA, B = 1).
- **DirectML diagnostic:** the full repeat ranges are in the batch-order table above. They don't overlap between reused and fresh sessions, so the medians alone do not overstate the effect. The plotting script refuses to draw the chart if they ever overlap.
- **PUCT selection:** the PR #5 report stores one run's medians only, so no range is available.

Nothing is interpolated or extrapolated; lines only connect measured batch sizes. Inference positions/s = 1000 · B / median time per batch; PUCT selections/s = 1000 · B / median time per call.

PUCT chart series: **WebGPU selection, end to end** is one whole production `GpuSelector.select` call on a GPU-resident snapshot, excluding snapshot serialization and upload (dawn.node WebGPU in Node). **CPU reference loop (Stage 1)** is `selectPuctAction` with per-call validation. **Lean CPU baseline** is a validation-free loop with precomputed tables. Each point is the median of 50 (B ≤ 256), 30 (B = 4,096) or 15 (B = 65,536) repetitions, and every GPU selection matched the CPU reference exactly.

What the figures do **not** show:
- The original single-run report (`MILESTONE2_INFERENCE_BENCH_2026-11-17.json`) is superseded and is not plotted. Its DirectML B ≥ 2 values are batch-order artifacts, and its "WebGPU fastest at 1,955 positions/s" headline no longer holds.
- No browser (onnxruntime-web) inference and no custom WGSL neural-network layers were measured. The inference charts are ONNX Runtime in Node.
- The PUCT chart is a separate workload: one PUCT selection step on tree snapshots, not MCTS and not neural-network inference. Its numbers come from PR #5 and aren't comparable with the inference charts.
- **B means different things on the two kinds of chart.** On the inference charts, B is the number of positions in one `session.run` call: B full Lc0 network evaluations. On the PUCT chart, B is the number of independent selection requests in one call, each choosing the best outgoing edge of one node in an immutable snapshot. No network runs. A given B therefore stands for a different amount and kind of work on each chart. Neither kind of chart measures end-to-end MCTS throughput (selection, expansion, evaluation and backup together, in nodes per second). "End to end" in the PUCT legend means one whole `GpuSelector.select` call, not a full search.

To reproduce, run from the repository root with Python 3.11 or later:

```sh
git checkout 2ba2975 -- scripts/plot-benchmarks.py scripts/requirements-plots.txt
python -m pip install -r scripts/requirements-plots.txt   # matplotlib 3.10.6, numpy 2.2.6
python scripts/plot-benchmarks.py           # writes docs/benchmarks/figures/
python scripts/plot-benchmarks.py --check   # regenerates in a temporary folder and compares byte for byte
```

- **Determinism:** the output is byte-identical between runs with the pinned matplotlib version. No timestamps or tool versions are embedded, text is drawn as paths, and the font is matplotlib's bundled DejaVu Sans.
- **Where the PUCT data comes from:** the PUCT chart reads `docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH_AC.json` if it is present (after PR #5 merges), otherwise `git show 40ffeaf:<that path>`. The script refuses the file unless its sha256 matches PR #5's committed report. If neither source is available, for example when PR #5's branch hasn't been fetched, it skips that chart with a message.
