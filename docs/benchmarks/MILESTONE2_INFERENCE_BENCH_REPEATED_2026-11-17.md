# Milestone 2 full-network ONNX Runtime inference, repeated runs (Node)

Stamp 2026-11-17T07:45:25.716Z · 3 independent runs per configuration · seed 20261117 · git 4fb214d (dirty; script hashes in the JSON) · ONNX Runtime 1.31.1 (Node) · AC power verified before and after every run

Host: Intel(R) Core(TM) Ultra 9 275HX, NVIDIA GeForce RTX 5060 Laptop GPU (driver 32.0.15.9608), Intel(R) Graphics (driver 32.0.101.8860), Microsoft Windows 11 Home 10.0.26200. Model sha256 `6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea`.

Each cell: median of the per-run medians of `await session.run(feeds)`, ± half the min–max range of the run medians as a percentage of that median, and positions per second from the median of medians.

| B | node-cpu-t4<br>CPU | node-cpu-t8<br>CPU | node-cpu-t16<br>CPU | node-dml-intel<br>Intel(R) Graphics | node-dml-nvidia<br>NVIDIA GeForce RTX 5060 Laptop GPU | node-webgpu-nvidia<br>NVIDIA GeForce RTX 5060 Laptop GPU |
|---|---|---|---|---|---|---|
| 1 | 7.34 ms (±11%) · 136/s | 6.55 ms (±7%) · 153/s | 5.67 ms (±7%) · 176/s | 12.61 ms (±2%) · 79/s | 5.32 ms (±13%) · 188/s | 7.17 ms (±5%) · 139/s |
| 2 | 11.57 ms (±6%) · 173/s | 9.40 ms (±9%) · 213/s | 7.51 ms (±3%) · 266/s | 14.02 ms (±7%) · 143/s | 5.37 ms (±2%) · 372/s | 7.75 ms (±3%) · 258/s |
| 4 | 22.10 ms (±7%) · 181/s | 17.22 ms (±7%) · 232/s | 14.15 ms (±4%) · 283/s | 16.73 ms (±2%) · 239/s | 5.86 ms (±2%) · 682/s | 8.21 ms (±4%) · 487/s |
| 8 | 38.63 ms (±7%) · 207/s | 25.50 ms (±2%) · 314/s | 22.35 ms (±5%) · 358/s | 21.94 ms (±9%) · 365/s | 6.60 ms (±2%) · 1213/s | 9.14 ms (±1%) · 875/s |
| 16 | 78.62 ms (±14%) · 204/s | 51.60 ms (±4%) · 310/s | 36.81 ms (±3%) · 435/s | 33.75 ms (±1%) · 474/s | 8.54 ms (±2%) · 1874/s | 12.05 ms (±3%) · 1327/s |
| 32 | 156.83 ms (±9%) · 204/s | 96.29 ms (±8%) · 332/s | 69.47 ms (±3%) · 461/s | 60.97 ms (±7%) · 525/s | 12.31 ms (±2%) · 2599/s | 18.75 ms (±3%) · 1706/s |
| 64 | 326.04 ms (±2%) · 196/s | 204.98 ms (±3%) · 312/s | 156.12 ms (±3%) · 410/s | 113.21 ms (±1%) · 565/s | 18.96 ms (±1%) · 3375/s | 34.26 ms (±4%) · 1868/s |
| 128 | 657.23 ms (±2%) · 195/s | 430.80 ms (±4%) · 297/s | 335.85 ms (±2%) · 381/s | 222.96 ms (±4%) · 574/s | 35.23 ms (±3%) · 3633/s | 72.04 ms (±3%) · 1777/s |

Limitations

- Both GPU providers keep two shape nodes on CPUExecutionProvider (ONNX Runtime's own choice): Slice (/attn_body/batch), Concat (/attn_body/pos_encoding_shape). GPU timings include them; no configuration is fully GPU-resident
- Strict no-CPU-fallback mode (session.disable_cpu_ep_fallback=1) refuses both GPU providers because of these two nodes (Phase 0 probe)
- Node WebGPU adapter selection is automatic (high-performance); it is not selectable through onnxruntime-node, so there is no Node WebGPU Intel configuration
- These are onnxruntime-node providers, not the browser app (onnxruntime-web wasm with at most 4 threads, and browser WebGPU); no browser result is claimed
- The model is the validated local candidate 6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea, not the models.json entry
- Every (run, configuration, batch size) uses a fresh process and session. A DirectML session reused across batch sizes is fast only for the first batch size it runs, so the single-run report MILESTONE2_INFERENCE_BENCH_2026-11-17.json (one session per configuration, ascending batch sizes) overstates DirectML latency for B ≥ 2
- Clocks were not pinned. nvidia-smi was sampled every 250 ms during each run (JSON `gpuClocks`); Intel GPU clocks were not recorded
- Power plan: Balanced. 3 runs per configuration in one session on one machine; spread is run-to-run, not machine-to-machine
- Timings include ONNX Runtime input upload and output readback; they exclude model loading, session creation, input encoding, policy softmax and search

Raw samples, run order, gates, placements, adapters and clock samples: `MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.json`
