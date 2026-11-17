# Milestone 2 DirectML NVIDIA small-batch diagnostic (Node; separate from the headline benchmark)

Stamp 2026-11-17T07:49:15.282Z · 3 repeats per variant · git 4fb214d (dirty; script hashes in the JSON) · AC power verified at start and end

| variant | B | median of repeat medians (ms) | min–max (ms) | positions/s | valid |
|---|---|---|---|---|---|
| shared-ascending | 1 | 5.06 | 4.75–5.09 | 198 | 3/3 |
| shared-ascending | 2 | 39.51 | 38.22–39.51 | 51 | 3/3 |
| shared-ascending | 4 | 47.04 | 46.58–54.46 | 85 | 3/3 |
| shared-ascending | 16 | 57.08 | 42.37–57.71 | 280 | 3/3 |
| shared-descending | 1 | 47.97 | 45.04–59.68 | 21 | 3/3 |
| shared-descending | 2 | 47.77 | 47.55–55.75 | 42 | 3/3 |
| shared-descending | 4 | 45.32 | 43.41–48.10 | 88 | 3/3 |
| shared-descending | 16 | 7.40 | 7.19–8.01 | 2162 | 3/3 |
| fresh-per-batch | 1 | 4.53 | 4.43–5.81 | 221 | 3/3 |
| fresh-per-batch | 2 | 4.98 | 4.61–5.84 | 402 | 3/3 |
| fresh-per-batch | 4 | 5.39 | 4.88–5.50 | 742 | 3/3 |
| fresh-per-batch | 16 | 7.95 | 7.28–8.13 | 2011 | 3/3 |
| fresh-per-batch-free-dimension-override | 1 | 4.96 | 4.48–5.12 | 202 | 3/3 |
| fresh-per-batch-free-dimension-override | 2 | 5.88 | 4.64–5.90 | 340 | 3/3 |
| fresh-per-batch-free-dimension-override | 4 | 5.09 | 5.06–5.74 | 786 | 3/3 |
| fresh-per-batch-free-dimension-override | 16 | 8.09 | 7.90–8.20 | 1977 | 3/3 |

- `shared-ascending`: one session, batch sizes 1,2,4,16 in order (as in the headline runner). Session input shapes: ["batch",112,8,8]
- `shared-descending`: one session, batch sizes 16,4,2,1 in order. Session input shapes: ["batch",112,8,8]
- `fresh-per-batch`: a fresh process and session for each batch size, dynamic batch dimension. Session input shapes: ["batch",112,8,8]
- `fresh-per-batch-free-dimension-override`: a fresh process and session for each batch size with freeDimensionOverrides { batch: B }; afterwards a run at another batch size probes whether the override took effect. Session input shapes: ["batch",112,8,8]. Mismatch probes: 1→2 accepted, 2→1 accepted, 4→1 accepted, 16→1 accepted, 1→2 accepted, 2→1 accepted, 4→1 accepted, 16→1 accepted, 1→2 accepted, 2→1 accepted, 4→1 accepted, 16→1 accepted

Raw samples: `MILESTONE2_INFERENCE_DML_DIAGNOSTIC_2026-11-17.json`
