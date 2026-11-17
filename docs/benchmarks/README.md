# Inference benchmark reports

Raw JSON reports of `npm run bench:inference` (`scripts/bench-inference.mjs`): full-network ONNX Runtime inference of the lc0 T1 256x10 model in **Node** (onnxruntime-node). These are not the browser app's onnxruntime-web paths. Reports are kept unchanged once saved, and the runner refuses to overwrite an existing file.

| File | Date | Runs | Status |
|---|---|---|---|
| `MILESTONE2_INFERENCE_BENCH_2026-11-17.json` | 2026-11-17 | 1 per configuration | Preliminary single run. Produced by the scripts in the commit that added this file (their sha256 values are in the report's `scripts` field; the report's `git.dirty` is true because they were not yet committed when it ran). Configurations ran in a fixed order and batch sizes ascending, so it carries no run-to-run spread |

All reports measure `await session.run(feeds)` only: no model loading, session creation, input encoding, policy softmax or search. Every GPU configuration keeps two shape nodes on ONNX Runtime's CPU provider (`Slice (/attn_body/batch)`, `Concat (/attn_body/pos_encoding_shape)`), as disclosed in each report. The model is the validated local candidate `6b01974d…`, not the `models.json` entry.
