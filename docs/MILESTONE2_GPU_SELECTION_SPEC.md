# Milestone 2: Batched PUCT Selection on a GPU-Resident Tree

Status: **approved specification; P0–P5 implemented, awaiting independent review.** This document is normative for `src/gpu/` and its tests. A change to any rule here needs a reviewed revision of this document first.

## 1. Scope

Milestone 2 has three requirements.

| | Requirement |
|---|---|
| R1 | WGSL kernels that perform batched PUCT selection |
| R2 | GPU-resident, indexed tree data structures |
| R3 | Actual CPU/GPU selection correctness comparisons on real WebGPU hardware |

**Approach.** Independent selection requests run against an **immutable** GPU-resident snapshot of a tree. One request selects the best outgoing edge of one node (§4). Requests share nothing, so a batch is processed in parallel without synchronization between requests.

**Out of scope.** Virtual loss, concurrent mutation, GPU backup, GPU expansion, full-tree descent, speculative multi-simulation semantics, a GPU `Search` backend, GPU gameplay integration, and any full-search speedup claim.

**Unchanged by Milestone 2.**
- `src/chess`, `src/search`, `src/mcts`, `src/engine`, including `contract.ts` and `PuctParams.backend`.
- `src/index.ts`, the package entry point.
- `app/` (the UI) and the evaluator work on other branches.
- Every existing test and every `tsconfig*.json`.

**Internal module.** `src/gpu/` is not exported through `src/index.ts`, the package entry, and is not imported by `app/`. It stays internal until a complete GPU search backend exists. EXP-1 (§9.1) enforces this. `npm run build` still emits `dist/gpu/*`, and `package.json` has no `exports` map, so the build output permits deep imports of those files. They are not a supported interface.

**Oracle.** The CPU implementation is authoritative. For every request, Stage 1 `selectPuctAction` on the node's original float64 statistics defines the correct answer. The GPU is judged against it under the float32 rule in §7.

## 2. Environment and dependencies

**Baseline (P0, 2026-11-12).**
- Node 24.22.2 (fnm) with npm 11.19.1, within the documented engine range `^22.12.0 || ^24.0.0 || >=26.0.0`.
- Node 22.20.0 cannot run `npm ci`, because `@lichess-org/chessground@10.5.0` declares `node >= 24` and `.npmrc` sets `engine-strict=true`. This is a pre-existing mismatch with the README's Node 22 claim; it belongs to the UI owner and is not changed here.
- Baseline on Node 24 before any Milestone 2 change: `npm ci` succeeds; `npm test` passes 461 of 461 tests in 30 files; `npm run check` and `npm run typecheck:app` pass.
- npm 11 reports that the `postinstall` scripts of `esbuild` and `webgpu` are "not yet covered by allowScripts". The baseline passes regardless. The `webgpu` postinstall only clears a macOS quarantine attribute and does nothing on Windows.
- The AC-verified benchmark (§15.8) and the final GPU suite run (§15.9) used Node 24.22.3, a patch release within the same engine range. Results before that date used Node 24.22.2.

**Dependency.** `webgpu@0.6.2` is the only new dependency: a devDependency, exact-pinned.
- It is Dawn's Node binding, the WebGPU implementation Chrome uses, including the Tint WGSL compiler.
- It ships a prebuilt `win32-x64` binary, `dawn.node`, together with `d3dcompiler_47.dll` and `dxcompiler.dll`.
- It adds four lockfile entries: `webgpu`, `@webgpu/types`, `debug` and `ms`. No other entry changes.

**`@webgpu/types` is not a direct dependency.**
- TypeScript 7.0.2's `lib.dom.d.ts` already declares the WebGPU types. With `skipLibCheck: false`, also referencing `@webgpu/types` produces 182–185 duplicate-identifier errors.
- It is installed only because `webgpu` depends on it, and nothing references it.
- GPU test code uses the DOM lib's types and loads `webgpu` through a typed dynamic import with a non-literal specifier, so the package's `types.d.ts`, which imports `@webgpu/types`, is never resolved.
- `src/gpu` depends only on the structural `GpuDeviceLike` interface (P3).

**Measured on this machine during the isolated check** (dawn.node 0.6.2, D3D12):

| Adapter | Vendor / architecture | Fallback | Driver | Notes |
|---|---|---|---|---|
| NVIDIA GeForce RTX 5060 Laptop GPU | nvidia / blackwell | false | 32.0.15.9608 | Hardware |
| Intel(R) Graphics | intel / xe-lpg | false | 32.0.101.8860 | Hardware |
| Microsoft Basic Render Driver | (WARP) | n/a | n/a | Software. **Requesting it segfaults dawn.node.** It is never requested (§8) |

- **Default device limits on both hardware adapters:** 8 storage buffers per stage, 256 invocations per workgroup, 65535 workgroups per dimension, 128 MiB storage binding, 16 KiB workgroup storage. Adapter maxima are higher, but the project requests only the defaults.
- **Vitest (corrected in P4):** the P0 observation that "two adapters in one Vitest worker crash it" was a misattribution. That test created each `GPU` object inline and kept no reference to it, which is the lifetime hazard described below. In P4, with references retained, both adapters ran in one Node process through forced GC in 3 of 3 runs; without retention the same script segfaulted in 2 of 2 runs. The runner still uses one process per adapter (§8), now for isolation rather than as a workaround.
- **Async pipeline creation (found in P2):** `GPUDevice.createComputePipelineAsync` segfaults dawn.node 0.6.2 on both adapters, under Node 22 and Node 24. Synchronous `createComputePipeline`, wrapped in a validation error scope, works and is what the P3 host must use.
- **Lifetime of the `GPU` object (found in P3):** dawn.node 0.6.2 segfaults when the `GPU` object returned by `create()` is garbage-collected while one of its devices is still in use. It reproduces on both adapters with `--expose-gc`. `acquireSelectionDevice` therefore keeps the `GPU` and adapter objects reachable for the device's lifetime, through a `WeakMap` keyed by the device, and also returns `gpu` on the result. A caller that injects its own device must keep them alive itself.

## 3. GPU buffer layout (R2)

Every member below is a 4-byte scalar, so WGSL alignment is 4 and the structs contain no implicit padding. P2/P3 verify the strides and offsets on hardware (PF-6). The isolated probe already measured them on both adapters.

### 3.1 Structures

```wgsl
struct NodeHeader {            // 32 bytes, array stride 32
  edgeStart:       u32,        // 0   first global edge slot of this node
  edgeCount:       u32,        // 4   0 for terminal nodes
  kind:            u32,        // 8   0 = expanded, 1 = terminal
  visitSum:        u32,        // 12  n(s) = Σ_b N(s,b), from Stage 1 parentVisitCount
  parentNode:      u32,        // 16  NONE for the root
  parentEdgeLocal: u32,        // 20  index of the parent's edge leading here; NONE for the root
  depth:           u32,        // 24  root = 0
  flags:           u32,        // 28  bit 0 SUBNORMAL_PRIOR, bit 1 PRIOR_F32_COLLISION
}

struct EdgeRecord {            // 20 bytes, array stride 20
  prior:      f32,             // 0   fround(P)
  totalValue: f32,             // 4   fround(W)
  visits:     u32,             // 8   N, exact
  child:      u32,             // 12  child node index; NONE exactly when visits == 0
  moveKey:    u32,             // 16  order-preserving key of the MoveId (§3.4)
}

struct Params {                // uniform, 32 bytes
  nodeCount: u32, tableLength: u32, requestCount: u32, gridWidth: u32,
  unvisitedValue: f32,         // fround(unvisitedValue)
  diagStride: u32,             // max edgeCount in the snapshot; 0 when diagnostics are off
  _pad0: u32, _pad1: u32,
}

struct SelectResult {          // 32 bytes, array stride 32
  status: u32, localIndex: u32, edgeSlot: u32, child: u32,
  parentVisits: u32, moveKey: u32, _pad0: u32, _pad1: u32,
}
```

`NONE = 0xFFFFFFFF`.

**Node flags.**
- `SUBNORMAL_PRIOR`: some edge has P > 0 while `fround(P)` is subnormal or 0.
- `PRIOR_F32_COLLISION`: two edges have different f64 priors but equal `fround` priors.

Both flags are informational: §7 uses the underlying values directly.

### 3.2 Bindings (group 0)

| Binding | Variable | Access | Contents | Usage |
|---|---|---|---|---|
| 0 | `nodes` | `storage, read` | `array<NodeHeader>` | `STORAGE \| COPY_SRC`, `mappedAtCreation`, **no `COPY_DST`** |
| 1 | `edges` | `storage, read` | `array<EdgeRecord>` | same as `nodes` |
| 2 | `tables` | `storage, read` | `array<f32>`: C[0..L) then S[0..L) | same as `nodes` |
| 3 | `requests` | `storage, read` | `array<u32>` node indices | `STORAGE \| COPY_DST` |
| 4 | `params` | `uniform` | `Params` | `UNIFORM \| COPY_DST` |
| 5 | `diag` | `storage, read_write` | `array<f32>`: q, u, score per (request, edge) | `STORAGE \| COPY_SRC`; 16 bytes when diagnostics are off |
| 6 | `results` | `storage, read_write` | `array<SelectResult>` | `STORAGE \| COPY_SRC` |

- **Totals:** 6 storage buffers and 1 uniform buffer. The kernel uses 256 invocations and 5136 bytes of workgroup memory, which fits the default limits, so the device is requested with no `requiredLimits`.
- **Snapshot buffers (0–2):** written once at creation and never writable afterwards.
- **Readback:** through a separate `MAP_READ | COPY_DST` staging buffer.

### 3.3 Indexing

- **Node order:** breadth-first from the root, which is node 0. Children are enqueued in edge order.
- **Edge order:** each expanded node's edges occupy `[edgeStart, edgeStart + edgeCount)` in the CPU's edge order. For a `SerialMcts` tree that is `legalMoveIds()` order, the order of `TreeView.edges`. So `localIndex` means exactly what Stage 1's `PuctSelection.index` means for the same edge list.
- **CPU-only side tables:**
  - node index → `history` and `fen`, where available;
  - node index ↔ history key;
  - edge slot → `MoveId`;
  - edge slot → the original f64 `prior` and `totalValue`, which the oracle uses.

### 3.4 Move keys: canonical `MoveId` order preserved exactly

**Domain.** A canonical `MoveId` matches `^[a-h][1-8][a-h][1-8][qrbn]?$`, with two further rules from `parseMoveId`: no same-square moves, and a promotion suffix only on a move to rank 1 or 8. Canonical IDs are a subset of the 64·64·5 = 20480 strings of the structural pattern.

**Encoding.** `key = (((ff·8 + fr)·8 + tf)·8 + tr)·5 + p`, where:
- files `a..h` → 0..7 and ranks `1..8` → 0..7;
- `p` is 0 for no promotion, then `b` = 1, `n` = 2, `q` = 3, `r` = 4.

**Proof that the order is preserved.**
- `compareMoveIds(a, b)` is JavaScript `<` on UTF-16 code units, and every character here is ASCII.
- In each of the first four positions the alphabet maps to digits in increasing order. In the promotion position, b < n < q < r maps to 1 < 2 < 3 < 4.
- If two strings differ within their first four characters, both orders are decided by the first differing position, which is the most significant differing mixed-radix digit.
- Otherwise one string is a strict prefix of the other: the four-character string without promotion sorts first, and its digit 0 is below 1–4.
- The encoding is therefore an order isomorphism from the structural strings onto [0, 20480), and in particular on canonical IDs.

**Serializer guards.** Any violation rejects the snapshot with `GpuSelectionError('move-order')`:
1. Each action is a canonical `MoveId`: `toMoveId(action) === action`. Decoding its key then reproduces the string. The serializer does not decode the key; this follows from the bijection proven below, which SER-1 checks exhaustively.
2. Keys are unique within each node.
3. For each node, sorting its edges with `compareMoveIds` gives strictly increasing keys.

Guard 3 cannot fail while the proof holds. It is kept so that a future change to `compareMoveIds` is caught when a snapshot is built, never later on the GPU.

### 3.5 Lookup tables

For a snapshot with largest visit sum `n_max`, the table length is `L = n_max + 1`.

- `C[n] = Math.fround(explorationCoefficient(schedule, n))`, using the Stage 1 function, so both schedules (including the `log1p` path and the overflow branch) are exactly the CPU's.
- `S[n] = Math.fround(Math.sqrt(n))`, which gives `S[0] = 0` exactly.
- Tables are built per (snapshot, PUCT options). Options are validated with Stage 1's `assertExplorationSchedule` and `assertUnitValue`.

### 3.6 Bounds (checked before upload; violations throw `GpuSelectionError`)

| Quantity | Bound | Code | Reason |
|---|---|---|---|
| Each edge's N; each node's `visitSum` | ≤ 2^24 − 1 | `bound-exceeded` | `f32(N)`, `1 + f32(N)` and table indices stay exact |
| `edgeCount` | expanded: 1..4096; terminal: 0 | `invalid-snapshot` / `bound-exceeded` | Chess has at most 218 legal moves; synthetic tests go up to 4096 |
| `nodeCount` | ≤ 2^24 | `bound-exceeded` | |
| `L` | 1..2^20 | `bound-exceeded` | Tables ≤ 8 MiB |
| P, N, W | Stage 1 `createEdgeStats` rules | `invalid-snapshot` | Same invariants as the CPU |
| Priors of an expanded node | Stage 1 `validatePriorDistribution` | `invalid-snapshot` | The oracle must be able to select at every node |
| Child links | `child === null ⇔ visits === 0`; each subtree object used once | `invalid-snapshot` | CPU invariant I2; the structure must be a tree |
| C₃₂[n] | ≥ 2^−100 | `table-underflow` | Keeps C normal, so the error model of §6 applies |
| C₃₂[n] · S₃₂[n] | < 2^120 | `table-overflow` | u ≤ C·S, so every intermediate and score is finite. WGSL may assume no infinities or NaNs |
| Bytes per buffer | ≤ `device.limits.maxStorageBufferBindingSize` | `device-limits` (P3) | |

## 4. One selection request (R1)

**Input.**
- A node index into the snapshot.
- Per-dispatch options: the exploration schedule, represented by the table, and `unvisitedValue`. These are exactly Stage 1's `PuctOptions`.

**Computation**, matching `src/search/select.ts`:
1. `n = Σ_b N(s,b)`, as an exact `u32` sum. This is the CPU's convention: completed visits only, never `1 + Σ N`.
2. For each edge, in f32:
   - `q = (N == 0) ? unvisitedValue : W / f32(N)`
   - `u = C[n] · ((P · S[n]) / (1 + f32(N)))`, with the same grouping as Stage 1
   - `score = q + u`
3. The argmax under Stage 1's strict order: larger score, then larger prior, then smaller `MoveId`. Key order equals `MoveId` order (§3.4), so the last rule becomes "smaller key". Comparisons are exact; there is no tolerance.

**Output**, one `SelectResult` per request:

| Code | Name | Meaning | CPU counterpart |
|---|---|---|---|
| 0 | `OK` | Valid selection | `selectPuctAction` returns |
| 1 | `INVALID_NODE` | Node index ≥ `nodeCount` | None |
| 2 | `TERMINAL_NODE` | Terminal node | `selectPuctAction([])` throws `empty-action-set` |
| 3 | `EMPTY_NODE` | Expanded node with no edges | Same; unreachable through the serializer, built only by raw test snapshots |
| 4 | `VISIT_SUM_MISMATCH` | GPU sum ≠ `visitSum` | Corrupted snapshot (raw test path only) |
| 5 | `TABLE_RANGE` | n ≥ `L` | Undersized table (raw test path only) |

On `OK`, the result also holds `localIndex`, `edgeSlot = edgeStart + localIndex`, the selected edge's `child` link (`NONE` if unexpanded), the GPU's own `n`, and the selected `moveKey`.

A request never follows a child link. The returned link is what a future full descent would use.

## 5. Dispatch algorithm (R1)

**Host.**
1. Validate the options; build or reuse the tables.
2. Split the requests into chunks of at most 2^22.
3. For each chunk:
   - `gridWidth = min(count, maxComputeWorkgroupsPerDimension)` and `gridHeight = ceil(count / gridWidth)`;
   - write `requests` and `params`;
   - `dispatchWorkgroups(gridWidth, gridHeight)`;
   - copy `results` (and `diag`, when enabled) to staging.
4. Await `mapAsync`, decode, and return frozen results in request order.

**Kernel (normative reference).** It compiled with zero compiler messages and returned hand-checked results on both adapters in the isolated probe.

```wgsl
const WG: u32 = 256u;
const NONE: u32 = 0xFFFFFFFFu;
override DIAG: bool = false;

struct Check { status: u32, edgeStart: u32, edgeCount: u32, visitSum: u32 }
var<workgroup> wCheck: Check;
var<workgroup> wSum: array<u32, WG>;
var<workgroup> wScore: array<f32, WG>;
var<workgroup> wPrior: array<f32, WG>;
var<workgroup> wKey: array<u32, WG>;
var<workgroup> wIdx: array<u32, WG>;

// Strict total order: larger score, then larger prior, then smaller key; NONE is lowest
fn better(sa: f32, pa: f32, ka: u32, ia: u32, sb: f32, pb: f32, kb: u32, ib: u32) -> bool {
  if (ib == NONE) { return ia != NONE; }
  if (ia == NONE) { return false; }
  if (sa != sb) { return sa > sb; }
  if (pa != pb) { return pa > pb; }
  return ka < kb;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r = wg.y * params.gridWidth + wg.x;            // built-ins and a uniform only: workgroup-uniform
  if (r >= params.requestCount) { return; }
  if (lid == 0u) {
    var c = Check(0u, 0u, 0u, 0u);
    let ni = requests[r];
    if (ni >= params.nodeCount) { c.status = 1u; }
    else {
      let h = nodes[ni];
      if (h.kind == 1u) { c.status = 2u; } else if (h.edgeCount == 0u) { c.status = 3u; }
      c.edgeStart = h.edgeStart; c.edgeCount = h.edgeCount; c.visitSum = h.visitSum;
    }
    wCheck = c;
  }
  let chk = workgroupUniformLoad(&wCheck);          // a barrier; makes the header uniform for control flow
  if (chk.status != 0u) {
    if (lid == 0u) { results[r] = SelectResult(chk.status, NONE, NONE, NONE, 0u, NONE, 0u, 0u); }
    return;
  }
  var s = 0u;                                       // exact Σ N; no overflow since Σ ≤ 2^24 − 1
  for (var i = lid; i < chk.edgeCount; i += WG) { s += edges[chk.edgeStart + i].visits; }
  wSum[lid] = s;
  workgroupBarrier();
  for (var st = WG / 2u; st > 0u; st /= 2u) {
    if (lid < st) { wSum[lid] += wSum[lid + st]; }
    workgroupBarrier();
  }
  let n = wSum[0];
  let inRange = n < params.tableLength;
  let ti = min(n, params.tableLength - 1u);
  let C = tables[ti];
  let S = tables[params.tableLength + ti];
  var bS = 0.0; var bP = 0.0; var bK = NONE; var bI = NONE;
  for (var i = lid; i < chk.edgeCount; i += WG) {
    let e = edges[chk.edgeStart + i];
    let nf = f32(e.visits);
    var q: f32;
    if (e.visits == 0u) { q = params.unvisitedValue; } else { q = e.totalValue / nf; }
    let u = C * ((e.prior * S) / (1.0 + nf));
    let sc = q + u;
    if (DIAG) { let d = (r * params.diagStride + i) * 3u; diag[d] = q; diag[d + 1u] = u; diag[d + 2u] = sc; }
    if (better(sc, e.prior, e.moveKey, i, bS, bP, bK, bI)) { bS = sc; bP = e.prior; bK = e.moveKey; bI = i; }
  }
  wScore[lid] = bS; wPrior[lid] = bP; wKey[lid] = bK; wIdx[lid] = bI;
  workgroupBarrier();
  for (var st = WG / 2u; st > 0u; st /= 2u) {
    if (lid < st && better(wScore[lid + st], wPrior[lid + st], wKey[lid + st], wIdx[lid + st],
                           wScore[lid], wPrior[lid], wKey[lid], wIdx[lid])) {
      wScore[lid] = wScore[lid + st]; wPrior[lid] = wPrior[lid + st];
      wKey[lid] = wKey[lid + st]; wIdx[lid] = wIdx[lid + st];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    var status = 0u;
    if (n != chk.visitSum) { status = 4u; } else if (!inRange) { status = 5u; }
    let slot = chk.edgeStart + wIdx[0];
    results[r] = SelectResult(status, wIdx[0], slot, edges[slot].child, n, wKey[0], 0u, 0u);
  }
}
```

**Properties.**
- **Uniformity:** every barrier executes in workgroup-uniform control flow.
- **Determinism:** keys are unique within a node, so `better` is a strict total order and the reduction result does not depend on reduction shape or thread timing.
- **Isolation:** tree buffers are read-only, there are no atomics, and request `r` writes only `results[r]` and its own `diag` range.
- **One source, two pipelines:** `DIAG` is a pipeline override constant.

## 6. Numerical model and error bound

**Notation.** u = 2^−24 (f32 unit roundoff). η = 2^−126 (smallest normal f32).

### 6.1 Device assumptions

| # | Assumption | Source | Checked by |
|---|---|---|---|
| A1 | `+`, `−` and `×` give `(a∘b)(1+δ) + e` with \|δ\| ≤ u and \|e\| ≤ η. The term `e` covers a subnormal result being flushed | WGSL: correctly rounded; flushing permitted | PF-2 |
| A2 | `a/b` is within 2.5 ULP when \|b\| ∈ [2^−126, 2^126]. ULP(x) ≤ 2u\|x\| for normal x, so `(a/b)(1+δ) + e` with \|δ\| ≤ 5u, \|e\| ≤ η | WGSL accuracy table | PF-3 (the bound uses the specified 2.5 ULP, not the measured value) |
| A3 | A subnormal input may be read as 0 | WGSL permits flushing | PF-4 records it |
| A4 | The expressions are evaluated in the order written; contracting into an FMA is allowed | Stated assumption | PF-5 records it. Contraction removes a rounding, so the bound still holds |
| A5 | Integer arithmetic is exact; `f32(N)` and `1 + f32(N)` are exact for N ≤ 2^24 − 1 | IEEE 754 / WGSL | Serializer bound |
| A6 | The same operations on the same operands give the same result within a dispatch | Stated assumption | G10 |
| A7 | No infinity or NaN arises | WGSL lets implementations assume this, so the host guarantees it | §3.6 overflow and underflow bounds |

**Host-side conversions.**
- `Math.fround` rounds correctly with gradual underflow: `x(1+δ) + e`, \|δ\| ≤ u, \|e\| ≤ 2^−150.
- `S = √n·(1+δS)` with \|δS\| ≤ u + 2^−53 + u·2^−53, because `Math.sqrt` is correctly rounded in f64 and is then rounded once more to f32.

**Product lemma.** If Σ\|δᵢ\| ≤ s ≤ 0.01, then \|Π(1+δᵢ) − 1\| ≤ e^s − 1 ≤ 1.006·s.

### 6.2 Derivation

The oracle's values are q₆₄, u₆₄ ≥ 0 and s₆₄. Let q̄ and ū be the exact real values from the same f64 inputs and the oracle's own C₆₄.

**q, visited edge.** The GPU computes q₃₂ = fl(W̃ / N), where W̃ = fround(W), possibly flushed.
- Relative error terms: rounding W (u) plus the division (5u), giving 1.006·6u = 6.04u.
- Absolute error terms: η/N + η ≤ 2.01η.
- The oracle's own error: \|q₆₄ − q̄\| ≤ 2^−53·\|q̄\|.
- **Result: \|q₃₂ − q₆₄\| ≤ 6.05u·\|q₆₄\| + 2.01η.**

**q, unvisited edge.** q₃₂ = fround(v) and q₆₄ = v. **Result: \|q₃₂ − q₆₄\| ≤ u·\|v\| + η.**

**u.** The GPU computes u₃₂ = fl(C₃₂ · fl(fl(P̃ · S) / (1 + N))).
- Relative error terms: C (u), P (u), S (≈ u), the first multiply (u), the division (5u) and the last multiply (u), totalling 10.0000001u. By the lemma, the relative error is ≤ 10.07u.
- Absolute error terms, from flushing P̃, the two intermediates and the result: **A_u = 1.01·C₃₂·(S + 2)·η + η**.
- The oracle's own four operations (√, ×, ÷, ×) contribute ≤ 4.03·2^−53·ū.
- **Result: \|u₃₂ − u₆₄\| ≤ 10.08u·u₆₄ + A_u.**

**Score.**
- s₃₂ = (q₃₂ + u₃₂)(1+δ) + e and s₆₄ = (q₆₄ + u₆₄)(1+θ), with \|θ\| ≤ 2^−53.
- So \|s₃₂ − s₆₄\| ≤ \|q₃₂ − q₆₄\| + \|u₃₂ − u₆₄\| + u(\|q₃₂\| + \|u₃₂\|) + η + 2^−53(\|q₆₄\| + u₆₄).
- Substitute the q and u bounds above. The second-order terms (≈ 6u² and 10u²) are covered by rounding the constants up.

### 6.3 The bound τ (frozen before any G-test runs)

**τⱼ = K_q · |q₆₄,ⱼ| + K_u · u₆₄,ⱼ + Aⱼ**

| Term | Value | Derivation |
|---|---|---|
| K_q, visited edge | **7.06u** | 6.05 + 1 (score rounding) + 2^−29, rounded up |
| K_q, unvisited edge | **2.01u** | 1 + 1 + 2^−29, rounded up |
| K_u | **11.1u** | 10.08 + 1 + 2^−29, rounded up |
| Aⱼ | **(4.1 + 1.03 · C₃₂ · (S + 2)) · η** | The absolute terms of q and u, propagated, plus the score's own flush term |

The component bounds used by G11:
- **q:** 6.05u·\|q₆₄\| + 2.01η when visited; u·\|v\| + η when unvisited.
- **u:** 10.08u·u₆₄ + A_u.
- **score:** τ.

**Validation policy.**
- G11 measures ρ = \|x₃₂ − x₆₄\| / (its bound) for q, u and score on every edge and records the largest ρ per adapter.
- **Any ρ > 1 is a failure** and must be investigated as a modelling or implementation error.
- These constants change only through a revised written derivation in this document, never by fitting them to observed data.

## 7. CPU/GPU equivalence rule (R3)

The oracle is Stage 1 `selectPuctAction(edges64, { exploration, unvisitedValue })` on the node's original f64 statistics, called unchanged. It returns the winner `b`, n, and each edge's q₆₄ and u₆₄. Let s₆₄ = q₆₄ + u₆₄ as Stage 1 computes it.

### 7.1 Integer outputs must always match exactly

- `status`, compared through the CPU counterpart in §4;
- `parentVisits = oracle.parentVisits`;
- `edgeSlot = edgeStart + localIndex`;
- `child` and `moveKey` are those of the selected edge.

### 7.2 Admissible set

**GPU prior.** P̃ⱼ = `{fround(Pⱼ)}` when that value is normal or exactly 0. Otherwise it is `{fround(Pⱼ), 0}`, because the device may flush it.

**Structurally tied with b.** Edge j is structurally tied with b when the two must produce bit-identical f32 scores (by A1 and A6). That holds if:
- n = 0: then `P̃·S = P̃·0 = +0` exactly, every edge divides the same operands, and q₃₂ = fround(v) for every edge, whatever the division accuracy; or
- j and b have identical (fround(P), fround(W), N), with P̃ certain.

**Dominated edge j** (it cannot be the GPU's pick):
- **D1:** s₆₄,b − s₆₄,j > τ_b + τ_j; or
- **D2:** j is structurally tied with b, and the f32 tie-break certainly prefers b. That means P̃_b > P̃_j for every possible flush outcome, or P̃_b = P̃_j certainly and key_b < key_j.

**Admissible set:** A = {b} ∪ {j : j is not dominated}.

**Claim.** Under A1–A7 and the §3.6 bounds, the GPU's pick g is always in A.
- If g were dominated by D1, then s₃₂,g ≤ s₆₄,g + τ_g < s₆₄,b − τ_b ≤ s₃₂,b, so b outranks g, a contradiction.
- If g were dominated by D2, then s₃₂,g = s₃₂,b and the tie-break prefers b, again a contradiction.
- So whenever \|A\| = 1, g = b. ∎

### 7.3 Classification

| Class | Condition | Outcome |
|---|---|---|
| `EXACT` | \|A\| = 1 and g = b | Required in every numerically unambiguous case |
| `NEAR_TIE` | \|A\| > 1 and g ∈ A | Allowed. Logged with its reason, gap = s₆₄,b − s₆₄,g, margin = τ_b + τ_g, both edges' f64 and f32 values, and their keys |
| `FAIL` | Anything else | Test failure. By the claim, a failure is always a kernel bug or a broken assumption, so there are no unexplained mismatches |

`NEAR_TIE` reasons:
- `SCORE_WITHIN_TAU`: the scores differ by no more than τ_b + τ_j.
- `PRIOR_F32_COLLISION`: two edges have different f64 priors that round to the same f32 prior.
- `SUBNORMAL_PRIOR`: a prior's f32 value is subnormal and may be flushed.

### 7.4 Further rules

- **Reporting:** the number and proportion of `NEAR_TIE` cases are reported per test, adapter and option set. There is **no ceiling**; they are not a pass/fail criterion.
- **Self-consistency:** with diagnostics on, g must be the strict-order argmax of the GPU's own f32 (score, prior, key) values, exactly. The priors are taken under one of the two A3 flush models: every subnormal f32 prior as stored, or every one read as 0 (`selfConsistent` in `test/helpers/equivalence.ts`).
- **Curated fixtures** (G1, G3, G4, G7): any `NEAR_TIE` is a failure. G2 contains deliberately constructed collision cases, each listing its expected class and reason. Any other outcome is a failure.

## 8. Adapters and the GPU test runner

**Discovery.** `scripts/run-gpu-tests.mjs` (`npm run test:gpu`) reads the adapter list in a child process by requesting a nonexistent adapter name. Listing alone is safe: it does not segfault.
- `PCZ_GPU_EXPECT="A,B"` reports any named adapter that is not listed as `UNAVAILABLE`.
- `PCZ_GPU_ONLY="A,B"` attempts only the named adapters.
- The report goes to `node_modules/.cache/pcz-gpu/<timestamp>/report.json` (gitignored).

**Hardware filter.**
- Reject by name before any request: `Microsoft Basic Render Driver`, `SwiftShader`, `llvmpipe`.
- After a request, require `isFallbackAdapter === false`, a d3d12, vulkan or metal backend, and a nonempty vendor.
- **How the backend is enforced (§15.10).** dawn.node 0.6.2's `GPUAdapterInfo` has no backend field, so the backend cannot be read back from the adapter. The runner takes each adapter's backend from Dawn's listing and reports any adapter outside the allowlist as `REJECTED_BACKEND`, without requesting it. For the others it passes `PCZ_GPU_BACKEND`, and the harness requests the adapter with Dawn's `backend=<backend>` option alongside `adapter=<name>`. Dawn then enumerates only that backend, so any adapter it returns is on it. The tests fail if `PCZ_GPU_BACKEND` is missing or outside the allowlist, and PF-1 records it. The guarantee therefore rests on Dawn honouring `backend=` and on the format of its listing message, not on a field read from the adapter.

**Execution.**
- One `vitest run --config vitest.gpu.config.ts` per hardware adapter, with `PCZ_GPU_ADAPTER=<name>` and `pool: 'forks'`.
- One device per test file, created in `beforeAll` and destroyed in `afterAll`.
- Targets: the RTX 5060, the Intel iGPU, and any other hardware adapter found.

**No skipped tests.**
- If the adapter cannot be acquired, `beforeAll` throws and every test fails.
- The GPU suite contains no `skip`, `skipIf` or `todo` (NOSKIP-1).

**Report.** The runner writes `report.json` (the location above) and prints a summary.
- **Printed, one line per adapter:** status (`PASSED`, `FAILED`, `CRASHED`, `UNAVAILABLE`, `REJECTED_SOFTWARE` or `REJECTED_BACKEND`), adapter name, backend, and the passed, failed, skipped and todo counts. A G5 line (selections, EXACT, `NEAR_TIE` count and proportion, FAIL) and a G11 line (maximum ρ for q, u and score) follow when present, then the cross-adapter comparison and the verdict.
- **In `report.json` only:** the test counts and failed tests, plus each adapter's per-test records. These include the adapter identity (vendor, architecture, device and driver description, from PF-1) and the preflight results.

**Exit status.**
- Nonzero if an attempted adapter is `FAILED` or `CRASHED`, or if no adapter `PASSED`.
- An `UNAVAILABLE` adapter is reported as **untested**, never as a pass.

**Test discovery.** GPU test files are named `*.gpu-test.ts`, which Vitest's default pattern (`*.{test,spec}.*`) does not match, so `npm test` stays GPU-free.

## 9. Tests

### 9.1 CPU suite (`npm test`; makes no claim about GPU correctness)

| ID | Phase | Content |
|---|---|---|
| SER-1 | P1 | Across all 20480 structural strings: sorting with `compareMoveIds` gives strictly increasing keys; decode∘encode is the identity; 10^6 seeded random pairs agree on comparison sign; every canonical ID (accepted by `parseMoveId`) encodes, and every structural non-canonical string is rejected |
| SER-1b | P1 | Malformed IDs (uppercase, `e7e8k`, lengths 3 and 6, ranks 0 and 9, wrong type) are rejected with `move-order` |
| SER-2 | P1 | Snapshots of `SerialMcts` trees (F1–F6 roots, seeded random positions, budgets up to 800, uniform and non-uniform evaluators): breadth-first order, contiguous edges, back links, `child = NONE ⇔ N = 0`, `visitSum = parentVisitCount`, local edge order = `TreeView` order, depth, flags, side tables |
| SER-3 | P1 | Decoding the raw bytes with an independent `DataView` reader rebuilds the tree: integers exact, P and W equal to `fround` of the f64 values |
| SER-4 | P1 | Every §3.6 rejection with its code, plus the `move-order` guards |
| TBL-1–5 | P1 | Bit equality with the definitions; relative error ≤ 2^−24 for C and ≤ 2^−24 + 2^−53 for S; `S[k²] = k`; `S[0] = 0`; monotonicity per schedule; `table-overflow`, `table-underflow` and length rejections |
| EXP-1 | P1 | The package entry exports no `src/gpu` symbol. No file in `src/` outside `src/gpu`, nor in `app/`, references `src/gpu` by a static, type-only, re-export, side-effect, dynamic, `require` or worker-URL import, and none has a dynamic import with a non-literal argument. The detector is itself tested on positive and negative examples (§15.10) |
| EQ-1 | P4 | τ evaluated by hand on fixed inputs; the A classifier on hand-built cases (D1, D2, every reason, the n = 0 structural tie) |
| FIX-1 | P4 | The G1 fixture edge sets, copied from `test/search/select.test.ts` into a shared module without changing that file, still reproduce Stage 1's results |
| NOSKIP-1 | P4 | The GPU suite source contains no skip, skipIf or todo |

### 9.2 GPU preflight (per adapter, before G1)

| ID | Check | On failure |
|---|---|---|
| PF-1 | Adapter identity and the hardware filter | Adapter marked `FAILED` |
| PF-2 | `+` and `×` correctly rounded on 2^20 random pairs | Adapter marked `FAILED` |
| PF-3 | Division worst case ≤ 2.5 ULP (worst case recorded) | Adapter marked `FAILED` |
| PF-4 | Subnormal handling | Recorded only |
| PF-5 | FMA contraction | Recorded only |
| PF-6 | Struct strides and offsets, `Params` binding at 32 bytes (and failing at 28), binding count ≤ the default limits, kernel compiles with zero messages for both `DIAG` values | Adapter marked `FAILED` |

### 9.3 GPU correctness matrix (`npm run test:gpu`)

Every row additionally requires exact integer outputs and zero `FAIL`.

| ID | Purpose | Pass rule | Mutant that must produce ≥ 1 `FAIL` |
|---|---|---|---|
| G1 | Stage 1 fixture edge sets (FIX-1) | All `EXACT` | M1 (n + 1), M6 (edge offset + 1) |
| G2 | Tie-breaks: n = 0, identical f32 inputs, promotion keys, built f32 prior collisions, subnormal priors. **G2b:** key order over random real `MoveId` subsets | Each case's predicted class and reason; G2b picks the `compareMoveIds` minimum | M3 (lower prior wins), M4 (larger key wins) |
| G3 | `unvisitedValue` ∈ {−1, −0.5, 0, 0.1, 0.5, 1} | All `EXACT` | M2 (ignores `unvisitedValue`) |
| G4 | `constant` cPuct ∈ {0.25, 1, 2.5, 10}; `pmcts-dynamic` with Table 1, cBase 1 and cBase 1e9; n ∈ {0, 1, 2, 3, 15, 16, 799, L − 1} | All `EXACT` | M1, M5 (C[0] for every n) |
| G5 | Every expanded node of real `SerialMcts` trees (F1–F6 roots, 50 seeded positions, uniform and hash-based evaluators, budgets 1–800), under 3 option sets | Every unambiguous case `EXACT`; every `NEAR_TIE` in A with a reason; counts and proportions reported | M1, M2, M6 |
| G6 | Batch independence: sizes 1 to 200000 (2D grid), shuffled, duplicated, with invalid requests mixed in | Each node's result bit-identical across batches and to its single-request result | — |
| G7 | Wide nodes: the real 218-move position (`R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1`); synthetic nodes of 257, 600 and 4096 edges; winner at index 0, 255, 256 or last | All `EXACT` | M6 |
| G8 | Status codes 1–5 (codes 3–5 through raw test snapshots) | Correct codes; valid neighbours in the batch unaffected | — |
| G9 | Immutability over 1,000 dispatches | `nodes`, `edges` and `tables` byte-equal to the upload; their `usage` lacks `COPY_DST` | — |
| G10 | 3 repeats per adapter | Results and diagnostics bit-identical. Across adapters, every `EXACT` selection is identical; other differences are reported | — |
| G11 | Diagnostic q, u and score for G1, G4, G5 and G7 | Every ρ ≤ 1; self-consistency exact; largest ρ recorded per adapter | — |

Mutant kernels are produced by string substitution inside test code only. The production WGSL source is never modified. They run through the real host path via the internal option `GpuSelector.create(device, { kernelSource })`, which exists only for these controls.

**Amendments made during P4.** None changes a bound or the §7 rule.
- **G1 predicted classes.** Two Stage 1 fixtures are near-ties by construction, so G1 lists a predicted class for each fixture instead of requiring EXACT for all. "Scores one f64 ulp apart" (W = 0.5 vs 0.5 + 2^−53) has identical f32 inputs. "Exact f64 score tie broken by prior" has scores 0.25·2/1 = 0.75·2/3 = 0.5 exactly. Each predicted class depends only on CPU values, and FIX-1 checks it on the CPU. The fixture-15 cases with N = 2^51 or c_puct = `Number.MAX_VALUE` cannot be represented (`bound-exceeded`, `table-overflow`); FIX-1 records them as excluded.
- **G4 sensitivity nodes.** The visit-total nodes are dominated by one edge whatever n or C is, so M1 and M5 never changed their decisions. Two hand-worked sensitivity nodes, one for M1 (n = 1, c_puct 1) and one for M5 (n = 799, dynamic c_base 1), give different picks under the real kernel and the mutant, with wide margins. Each must be EXACT under the real kernel and FAIL under its mutant. Tables in G1–G5 are built `maxVisitSum + 16` long (G4: 1024 or 2^20), so clamping at L − 1 cannot hide M1.
- **G5 controls cover all G5 trees** and all three option sets. M2 is applied only where `unvisitedValue ≠ 0`.
- **PF-3 is measured from `fround(a / b)`.** A result within 2.5 ULP of the exact quotient is at most 3 ULP from that value, so PF-3 asserts ≤ 3 and records the measured worst case.

## 10. Benchmark (P5)

- **Scope:** batched single-node selection only, on 800-node snapshots. Batch sizes {1, 16, 256, 4096, 65536}, with request nodes drawn by `createRng` with a fixed seed.
- **Reported separately:** upload time; GPU time (`timestamp-query` is available on both adapters); dispatch plus readback; and a CPU loop of `selectPuctAction` that includes Stage 1's per-call validation.
- **Output:** JSON with adapter details. **No full-search speedup is claimed.**

**Amendments made during P5.** None changes the kernel, the host, a bound, or the §7 rule. The methodology is in §15.1.
- **Runner.** `scripts/bench-gpu-select.mjs` runs `test/gpu-bench/select.gpu-bench.ts` through `vitest.gpu-bench.config.ts`, once per hardware adapter in its own process, as `npm run test:gpu` does. Vitest is used only as the TypeScript loader, so the benchmark reuses the P4 tree builders and the §7 classifier. Neither `npm test` nor `npm run test:gpu` matches `*.gpu-bench.ts`.
- **Workloads.** W1 is the G6/G9 tree. The second planned workload, the 218-move position, has a mate in one: 800 simulations all revisit the one terminal child, which gives a 2-node snapshot. It was replaced by a seeded midgame position (W2), and the benchmark now rejects any workload with fewer than 700 expanded nodes.
- **Phase timing.** `GpuSelector.select` is timed unchanged for end-to-end latency. A bench-only replica of its dispatch times the phases separately and adds timestamp queries. The replica uses the same `SELECT_WGSL`, override constant, bindings, `dispatchGrid`, `encodeParams` and `decodeResults`. Its results must be bit-identical to `GpuSelector.select`'s, or the run fails.
- **Timestamp resolution.** Dawn quantizes timestamps to 2^16 ns by default. The probe measured a 1-workgroup dispatch as 0 or 65536 ns. The benchmark device is created with `disable-dawn-features=timestamp_quantization`, which changes only the reported timestamps, and with the `timestamp-query` feature.
- **Correctness gate.** Every timed GPU result is classified against the CPU oracle with the unchanged P4 rule. Any `FAIL` fails the run.

## 11. Acceptance criteria

**R1: Kernels**
- PF-6 passes, and the kernel compiles with zero messages for both `DIAG` values.
- The kernel only reads tree buffers, uses no atomics, and writes only its own result slot.
- One dispatch handles 1 to over 65535 requests, using a 2D grid when needed.
- G6 and G8 pass.
- G1–G4 pass, and their mutants fail.

**R2: Tree**
- The §3 layout is verified on hardware (PF-6).
- The move-key order isomorphism is proven (§3.4) and tested (SER-1, SER-1b, G2b), and the serializer rejects any snapshot it cannot guarantee.
- SER-2 to SER-4, TBL-1–5 and G9 pass.
- EXP-1 passes.

**R3: Comparisons**
- G1–G11 run on real hardware WebGPU.
- Every unambiguous case is `EXACT`, and every `NEAR_TIE` lies in A with a recorded reason. Zero `FAIL`.
- Every ρ ≤ 1.
- Every mutant fails its target test.
- The CPU suite and the GPU suite are separate.

**Adapters**
- At least one hardware adapter `PASSED`, and no attempted adapter `FAILED` or `CRASHED`.
- The RTX 5060 and the Intel iGPU are both attempted where available. Any adapter that could not be tested is recorded as untested.

**Repository**
- `npm run check` passes.
- `git diff --exit-code 182fd9b -- src/chess src/search src/mcts src/engine src/index.ts app test/chess test/search test/mcts test/engine tsconfig.json tsconfig.test.json tsconfig.build.json` reports no change.
- `package.json` changes only by `webgpu` plus the `test:gpu` and `bench:gpu-select` scripts.

## 12. Module layout

```
src/gpu/                      internal; not exported from src/index.ts
  errors.ts                   GpuSelectionError and its codes                              P1
  layout.ts                   byte layout constants, NONE, kinds, flags, bounds            P1
  move-key.ts                 encodeMoveKey / decodeMoveKey                                P1
  snapshot.ts                 serializeTree(TreeInput) → IndexedTree (pure CPU)            P1
  tables.ts                   buildSelectionTables(options, L)                             P1
  select.wgsl.ts              the §5 kernel as a TS string                                 P2
  device.ts, upload.ts, select.ts   GpuDeviceLike, immutable upload, dispatch, readback    P3
test/gpu-cpu/*.test.ts        CPU suite (§9.1)
test/helpers/gpu.ts           test trees, hash evaluator, independent snapshot decoder     P1
test/helpers/mock-gpu.ts      mock device for test/gpu-cpu/host.test.ts                    P3
test/helpers/equivalence.ts   the §6–§7 oracle, admissible set and classifier (EQ-1)       P4
test/helpers/gpu-select-fixtures.ts   G1 fixture edge sets (FIX-1)                         P4
vitest.gpu.config.ts          config of the GPU suite                                      P3
test/gpu/*.gpu-test.ts        GPU suite (§9.2–9.3)                                         P4
test/gpu/{harness,trees,workloads}.ts   shared GPU-suite harness, trees and workloads      P4
scripts/run-gpu-tests.mjs     per-adapter runner and report                                P4
scripts/bench-gpu-select.mjs  benchmark runner, one process per adapter                    P5
scripts/bench-support.mjs     --out parsing, no-overwrite copy, Git provenance (§15.10)     P5
test/gpu-cpu/bench-support.test.ts   those helpers, the --out CLI exits, backend allowlist   P5
test/gpu-bench/select.gpu-bench.ts   the benchmark (vitest.gpu-bench.config.ts)              P5
test/helpers/lean-select.ts   lean CPU selection baseline (§15.7)                          P5
test/helpers/bench-order.ts   seeded measurement-order rotation (§15.7)                    P5
test/gpu-cpu/lean-select.test.ts   lean baseline = Stage 1 picks; rotation reproducible    P5
docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH_AC.json   raw report of the 2026-11-15 AC-verified run (§15.8), primary   P5
docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH.json   raw report of the 2026-11-12 battery run (§15.1–15.5), kept unchanged   P5
docs/benchmarks/README.md     index of benchmark reports and their power state             P5
```

## 13. Phase log

| Phase | Status | Notes |
|---|---|---|
| P0 | Done | This document. Baseline recorded in §2. `webgpu@0.6.2` added |
| P1 | Done, awaiting review | `src/gpu/{errors,layout,move-key,snapshot,tables}.ts`; `test/gpu-cpu/{move-key,snapshot,tables,exports}.test.ts`; `test/helpers/gpu.ts`. SER-1, SER-1b, SER-2 to SER-4, TBL-1–5 and EXP-1 pass (133 tests); `npm run check` passes 594 of 594 tests on Node 24.22.2 |
| P2 | Done, awaiting review | `src/gpu/select.wgsl.ts`: the §5 kernel with the §3.1 structs and §3.2 bindings, plus binding, status and size constants. `test/gpu-cpu/select-wgsl.test.ts` (20 static tests) checks it against `layout.ts`, the §3.1 struct text, the §3.2 binding table, the §5 kernel text, and the semantic expressions. A compile-only check outside the suites (no dispatch): zero compiler messages, and both `DIAG` pipelines created on the RTX 5060 and the Intel iGPU. **No parity claim until P4** |
| P3 | Done, awaiting review | `src/gpu/device.ts`: structural types, acquisition with the software-adapter filter, limit checks, error scopes. `src/gpu/upload.ts`: immutable snapshot and table buffers. `src/gpu/select.ts`: `GpuSelector` with synchronous pipelines, preconditions, chunked 2D dispatch, readback, device-loss and mapping errors, cleanup. `vitest.gpu.config.ts` plus `test/gpu/host-smoke.gpu-test.ts`: 4 smoke tests passed on the RTX 5060 and on the Intel iGPU. They check hand-worked selections, status codes, diagnostics readback, a 65535 × 2 grid and real usage constants. **This is not a parity claim** |
| P4 | Done, awaiting review | `npm run test:gpu` on 2026-11-12 (Node 24.22.2, dawn.node 0.6.2, D3D12). **RTX 5060** (nvidia / blackwell, driver 32.0.15.9608) and **Intel iGPU** (intel / xe-lpg, driver 32.0.101.8860): **112 of 112 passed on each, 0 failed, 0 skipped, 0 todo**. Microsoft Basic Render Driver: rejected as software and never requested. Verdict PASS. Details in §14 |
| P5 | Done, awaiting review | Battery run: `npm run bench:gpu-select` on 2026-11-12 (Node 24.22.2, dawn.node 0.6.2, D3D12) on the RTX 5060 and the Intel iGPU, both COMPLETED (§15.1–15.6). **Primary, AC-verified run** on 2026-11-15 (Node 24.22.3), with the lean CPU baseline, rotated order and per-adapter power records of §15.7: both adapters COMPLETED and `AC-verified` (§15.8). In each run, 2 workloads × 5 batch sizes per adapter. All 279,620 classified GPU selections were EXACT, 0 NEAR_TIE, 0 FAIL; these are the final repetition of every workload × batch size × adapter. Instrumented and production paths were bit-identical. Current test totals are in §15.9, traceability in §16 |

## 14. P4 correctness results

All values below were measured on 2026-11-12 and were identical on both adapters unless stated.

**Preflight**
- PF-2: `+` and `×` correctly rounded on 2^20 pairs.
- PF-3: worst division 2 ULP from `fround(a / b)`.
- PF-4: subnormal inputs and results are flushed to 0.
- PF-5: no FMA contraction observed.
- PF-6: strides 32 and 20 bytes; `Params` binds at 32 bytes and is rejected at 28; zero compiler messages; default limits suffice.

**Classifications**

| Test | Selections | EXACT | NEAR_TIE | FAIL | NEAR_TIE reasons and outcome |
|---|---|---|---|---|---|
| G1 | 22 | 20 | 2 | 0 | Both `SCORE_WITHIN_TAU`, as predicted. The exact score tie: the GPU agreed with the CPU. The one-ulp case: the GPU picked a2a3, the other member of A |
| G2 + G2b | 209 | 205 | 4 | 0 | `PRIOR_F32_COLLISION` (GPU took the smaller key, as predicted), `SUBNORMAL_PRIOR`, and two `SCORE_WITHIN_TAU`. The GPU picked a different member of A in 3 of the 4 |
| G3 | 2502 | 2502 | 0 | 0 | — |
| G4 | 58 | 58 | 0 | 0 | — (including both sensitivity nodes) |
| G5 | 26625 (8875 expanded nodes of 74 trees × 3 option sets) | 26625 | **0 (0.000%)** | 0 | Real search trees produced no numerically ambiguous selection |
| G7 | 26 | 26 | 0 | 0 | — (the 218-move root, plus widths 257, 600 and 4096) |
| G11 | 1329 | 1327 | 2 | 0 | The two G1 near-ties |

**Negative controls.** Every mutant was detected.
- On G5 trees: M1 failed 36 of 26625, M2 1552 of 8875, and M6 26510 of 26625.
- M3, M4, M5 and the G1, G3, G4 and G7 controls each produced at least one FAIL.

**Error bound (G11).** Over 31337 edges, the largest ρ was:

| Component | RTX 5060 | Intel iGPU |
|---|---|---|
| q | 0.165 | 0.186 |
| u | 0.233 | 0.233 |
| score | 0.277 | 0.212 |

Every value is well within the frozen bound (ρ ≤ 1), and every pick was self-consistent.

**Batching and status (G6, G8).**
- Batches of 1, 255, 256, 257, 65535, 65536 (65535 × 2) and 200000 (65535 × 4) gave each node a result bit-identical to its single-request result.
- Status codes 1–5 were correct, and valid neighbours were unaffected.

**Immutability and lifecycle (G9).**
- After 1,000 dispatches of 801 requests, 401,680 bytes of nodes, edges and tables were unchanged.
- WebGPU rejected a `writeBuffer` into the node buffer: "usage (CopySrc|Storage) doesn't include CopyDst".
- Using a destroyed snapshot or tables, or a disposed selector, gave `resource-destroyed`.
- A device destroyed before a call, and a device destroyed with a 200000-request dispatch in flight, both gave `device-lost`. Nothing crashed.

**Determinism (G10).**
- Within each adapter, 99 workloads gave bit-identical results and diagnostics in three runs.
- Across adapters, all 99 workloads gave identical results, with no disagreement on any EXACT selection.
- Diagnostic f32 bits differed in 11 workloads: the seven G4 n = 15 nodes, the three F6-at-100 option sets, and the 218-move tree. That is consistent with division accuracy (A2) differing between implementations; the selections were identical.

**Object lifetime.** Under forced GC, all of these passed on each adapter with the caller holding only the device or the selector:
- 10 cycles of acquire, dispatch and destroy;
- a selector used for 200 dispatches;
- 3 selectors on one device.

**Host bug found and fixed.** `GpuSelector.select` used `results.push(...decoded)`, which overflows the call stack at about 125,000 results in one chunk. G6 found it at 200000 requests. It now uses a loop, and a mock test covers 200000 requests.

**Not exercised by tests in P1, with reasons:**
- The `nodeCount ≤ 2^24` bound. Reaching it needs a 16-million-node input. The check is a single comparison during breadth-first numbering.
- §3.4 guard 3 (`compareMoveIds` order of the keys). It cannot fail while the §3.4 proof holds; SER-1 checks the proof exhaustively.
- The `device-limits` code. **Resolved in P3:** it was added to `GpuSelectionErrorCode` (`src/gpu/errors.ts`) and is tested in `test/gpu-cpu/host.test.ts`, so it is no longer unexercised.

## 15. P5 selection benchmark results

**This is a selection-only microbenchmark.** It measures one step of PUCT, choosing the best edge of independent nodes in an immutable snapshot. It does not measure MCTS, and **no full-search speedup, GPU expansion, GPU backup, PMCTS, or browser gameplay result is claimed** (§16.2).

**Primary result: the AC-verified run of 2026-11-15 (§15.8).** There, GPU end-to-end selection is faster than the Stage 1 reference CPU loop from B = 256 on. It is **slower than the lean CPU baseline at every measured batch size**, on both adapters and both workloads.

### 15.1 Method

> **Battery-powered run, retained unchanged for reference.** §15.1–15.5 report the run of 2026-11-12 (`docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH.json`, unchanged). It was made on battery power, before the lean CPU baseline, the rotated measurement order and per-adapter power recording existed (§15.7). It has been superseded as the primary result by the AC-verified run in §15.8. The two runs are not a controlled power or clock comparison (§15.8, "AC and battery runs compared").

**Environment** (run of 2026-11-12, `docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH.json`)

| | RTX 5060 | Intel iGPU |
|---|---|---|
| Adapter | NVIDIA GeForce RTX 5060 Laptop GPU (nvidia / blackwell) | Intel(R) Graphics (intel / xe-lpg) |
| Backend and driver | D3D12, 32.0.15.9608 | D3D12, 32.0.101.8860 |
| Device features | `core-features-and-limits`, `timestamp-query` | same |
| Device limits (default, requested) | storage binding 128 MiB, max buffer 256 MiB, 65535 workgroups per dimension, 256 invocations, 16 KiB workgroup storage, 8 storage buffers per stage | same |
| Adapter maxima (not requested) | storage binding 2 GiB, 1024 invocations, 32 KiB workgroup storage, 16 storage buffers | see JSON |

- **Runtime:** Node 24.22.2 (V8 13.6), win32-x64, with WebGPU through dawn.node (npm `webgpu` 0.6.2). **No browser was benchmarked**; a browser's WebGPU adds its own IPC and scheduling, so browser numbers will differ.
- **Host:** Intel Core Ultra 9 275HX (24 logical CPUs), 31.5 GiB, Windows 11 (10.0.26200).
- **Power: battery.** The only reading was taken once, at the end of the run: `Win32_Battery.BatteryStatus = 1`. `BatteryStatus` 1 is documented as "Other" and is commonly reported while discharging. The AC line status from the Windows power API was not recorded for this run. Laptop CPU and GPU clocks depend on the power source, so absolute numbers may differ on AC power.
- **Run order:** one adapter at a time, each in its own process, with the Intel iGPU first.

**Workloads.** Both are 801-node `SerialMcts` snapshots, grown with Table 1 and the hash evaluator, and queried with Table 1 and `unvisitedValue` 0.

| | Root | Expanded nodes | Edges | Max width | Mean width per request | Upload bytes (nodes + edges + tables) |
|---|---|---|---|---|---|---|
| W1 | initial position, 800 simulations | 801 | 18,476 | 38 | 20.0–23.1 | 25,632 + 369,520 + 6,408 |
| W2 | seeded midgame (55 plies, 35 legal moves), 800 simulations | 801 | 26,152 | 48 | 31.4–36.0 | 25,632 + 523,040 + 6,408 |

**Requests.** For batch size B, B node indices are drawn uniformly from the expanded nodes by `createRng(565 + B)`. The **same `Uint32Array` goes to the CPU, the production GPU path, and the instrumented GPU path**. The snapshot, tables and options are identical too.

**What each column measures**

| Measurement | What is timed |
|---|---|
| CPU | A loop of Stage 1 `selectPuctAction` over the B requests, including its per-call validation, on f64 edge lists prebuilt once from the snapshot's side tables. Single-threaded JavaScript with no worker parallelism; this is the reference implementation, not a tuned CPU baseline |
| Serialize | `serializeTree(TreeView)`, the CPU-side work of producing the snapshot |
| Upload | `uploadSnapshot` + `uploadSelectionTables` (host time), then also until `queue.onSubmittedWorkDone()` |
| Pipeline init | `GpuSelector.create`: shader module, compilation info, and both `DIAG` pipelines. Cold is the first call in the process; warm is 10 further calls. Device acquisition is reported separately |
| GPU end-to-end | Production `GpuSelector.select` on a resident snapshot: per-call buffers, error scopes, writes, dispatch, copy, `mapAsync`, decode, and buffer destruction |
| Encode + submit | Instrumented replica: per-call buffers, request and Params writes, bind group, encoding, until `submit()` returns |
| Submit → done | Until `onSubmittedWorkDone()` resolves: queueing, execution, and completion signalling. **This is a host-observed interval, not kernel time** |
| Kernel (timestamp) | End − begin `timestampWrites` of the compute pass, on the GPU clock, with quantization off. **This is the only GPU-execution figure** |
| Readback | `mapAsync` of the already-complete staging buffer, then copying out and unmapping |
| Decode | `decodeResults` into frozen result objects |
| One-shot | Serialize + build tables + upload + `select(B)` with a fresh snapshot each time |

**Repetitions.**
- B ≤ 256: 20 warm-up and 50 measured repetitions. B = 4096: 10 and 30. B = 65536: 5 and 15.
- Upload: 3 warm-up and 20 measured. One-shot: up to 3 warm-up and up to 15 measured.
- `gc()` runs between warm-up and measurement.
- Each statistic is computed over its measured repetitions: median, mean, standard deviation, CV, min, p10, p90 and max, all in the JSON. The tables below give the median and the p10–p90 range.
- Throughput is B / median. Per-request time is median / B, an amortized figure.
- **Timer:** `performance.now()` on the host.

### 15.2 Correctness of what was timed

On both adapters, every (workload, batch size) passed both checks:
- the instrumented and production paths returned bit-identical results;
- under the §7 rule, all **279,620** classified selections (69,905 per workload per adapter) were **EXACT**, with **0 NEAR_TIE and 0 FAIL**. The GPU's pick equalled the CPU's on every request.

The P4 classifications and exclusions (§14) are unchanged, and no bound or rule was relaxed.

### 15.3 Fixed costs

| | RTX 5060 | Intel iGPU |
|---|---|---|
| Device acquisition, first in process (adapter + device) | 455.5 ms | 419.3 ms |
| `GpuSelector.create`, cold | 57.5 ms | 59.2 ms |
| `GpuSelector.create`, warm median [p10–p90] | 47.4 [46.7–51.0] ms | 51.0 [49.4–51.7] ms |
| First `select` after the cold create (1 request) | 5.1 ms | 8.6 ms |
| W1 serialize, median | 48.1 ms | 48.7 ms |
| W1 build tables, median | 0.19 ms | 0.19 ms |
| W1 upload, host [p10–p90] / until queue idle | 2.18 [1.22–4.86] / 2.22 ms | 1.57 [1.04–3.82] / 1.62 ms |
| W2 serialize, median | 75.2 ms | 74.4 ms |
| W2 upload, host [p10–p90] / until queue idle | 3.80 [1.22–4.72] / 3.83 ms | 3.39 [1.08–4.04] / 3.41 ms |

### 15.4 Selection latency and throughput (battery run)

Medians in ms, with the p10–p90 range in brackets. **CPU / GPU** is the CPU median divided by the GPU end-to-end median; below 1, the CPU is faster.

**RTX 5060**

| Workload | B | CPU | GPU end-to-end | Kernel (timestamp) | CPU / GPU | GPU end-to-end throughput (req/s) | One-shot incl. serialize + upload |
|---|---|---|---|---|---|---|---|
| W1 | 1 | 0.026 [0.025–0.035] | 0.836 [0.770–1.257] | 0.0038 | 0.03 | 1.2 × 10³ | 56.0 |
| W1 | 16 | 0.213 [0.102–0.331] | 0.819 [0.709–1.187] | 0.0037 | 0.26 | 2.0 × 10⁴ | 54.8 |
| W1 | 256 | 3.41 [2.52–3.85] | 0.885 [0.707–1.343] | 0.0088 | 3.9 | 2.9 × 10⁵ | 52.6 |
| W1 | 4096 | 53.9 [49.7–57.1] | 2.83 [2.11–4.83] | 0.083 | 19.0 | 1.4 × 10⁶ | 53.9 |
| W1 | 65536 | 851 [833–887] | 21.1 [19.0–29.1] | 1.343 | 40.3 | 3.1 × 10⁶ | 72.8 |
| W2 | 1 | 0.016 [0.009–0.021] | 0.757 [0.555–1.053] | 0.0038 | 0.02 | 1.3 × 10³ | 79.2 |
| W2 | 16 | 0.284 [0.199–0.445] | 0.827 [0.580–0.954] | 0.0037 | 0.34 | 1.9 × 10⁴ | 81.0 |
| W2 | 256 | 5.17 [3.40–5.79] | 0.806 [0.693–1.111] | 0.0087 | 6.4 | 3.2 × 10⁵ | 84.3 |
| W2 | 4096 | 77.2 [66.6–80.2] | 2.15 [2.02–3.75] | 0.083 | 36.0 | 1.9 × 10⁶ | 80.3 |
| W2 | 65536 | 1187 [1144–1212] | 20.5 [19.4–30.8] | 1.347 | 58.0 | 3.2 × 10⁶ | 100.6 |

**Intel iGPU**

| Workload | B | CPU | GPU end-to-end | Kernel (timestamp) | CPU / GPU | GPU end-to-end throughput (req/s) | One-shot incl. serialize + upload |
|---|---|---|---|---|---|---|---|
| W1 | 1 | 0.012 [0.011–0.014] | 0.838 [0.673–1.135] | 0.032 | 0.01 | 1.2 × 10³ | 54.5 |
| W1 | 16 | 0.210 [0.097–0.329] | 0.855 [0.662–1.282] | 0.031 | 0.25 | 1.9 × 10⁴ | 51.3 |
| W1 | 256 | 3.52 [3.11–3.70] | 1.08 [0.96–1.28] | 0.064 | 3.3 | 2.4 × 10⁵ | 50.5 |
| W1 | 4096 | 54.7 [51.2–58.8] | 2.88 [2.41–3.19] | 0.526 | 19.0 | 1.4 × 10⁶ | 51.6 |
| W1 | 65536 | 848 [822–863] | 26.0 [22.2–27.7] | 9.495 | 32.6 | 2.5 × 10⁶ | 78.8 |
| W2 | 1 | 0.031 [0.014–0.040] | 0.691 [0.640–1.009] | 0.032 | 0.04 | 1.4 × 10³ | 77.8 |
| W2 | 16 | 0.279 [0.174–0.434] | 0.708 [0.651–1.057] | 0.028 | 0.39 | 2.3 × 10⁴ | 77.1 |
| W2 | 256 | 4.44 [3.82–5.30] | 1.08 [1.02–1.25] | 0.079 | 4.1 | 2.4 × 10⁵ | 75.0 |
| W2 | 4096 | 70.1 [64.0–75.0] | 2.92 [2.59–3.18] | 0.541 | 24.0 | 1.4 × 10⁶ | 81.6 |
| W2 | 65536 | 1154 [1134–1177] | 28.7 [27.1–32.6] | 9.504 | 40.2 | 2.3 × 10⁶ | 107.2 |

In this battery run, CPU reference throughput was 3.3–8.6 × 10⁴ requests/s at every batch size, which is 12–31 µs per request: it is linear in B and grows with node width. The lowest amortized GPU end-to-end time was 0.31 µs per request (RTX, W2, B = 65536).

**Phase breakdown, W1** (medians, ms; the medians do not sum exactly to the median total)

| Adapter | B | Encode + submit | Submit → done | Kernel (timestamp) | Readback | Decode | Instrumented total | Production end-to-end |
|---|---|---|---|---|---|---|---|---|
| RTX 5060 | 1 | 0.591 | 0.215 | 0.0038 | 0.056 | 0.009 | 0.876 | 0.836 |
| RTX 5060 | 4096 | 0.625 | 0.542 | 0.083 | 0.159 | 0.809 | 2.20 | 2.83 |
| RTX 5060 | 65536 | 1.281 | 3.001 | 1.343 | 0.833 | 13.36 | 18.06 | 21.13 |
| Intel iGPU | 1 | 0.566 | 0.177 | 0.032 | 0.053 | 0.008 | 0.811 | 0.838 |
| Intel iGPU | 4096 | 0.694 | 0.844 | 0.526 | 0.171 | 0.834 | 2.42 | 2.88 |
| Intel iGPU | 65536 | 1.107 | 10.52 | 9.495 | 0.841 | 12.57 | 25.18 | 26.02 |

**Variability.**
- Kernel timestamps were stable. On the RTX the CV was ≤ 0.21, and ≤ 0.004 from B = 4096 on, except W1 at B = 16, where an outlier gave p90 0.020 ms and CV 1.03. On the Intel iGPU the CV was ≤ 0.26.
- End-to-end GPU latency varied more, with CV 0.08–0.86, the largest at small B. Its p90 was up to 1.75× its median: host and driver scheduling dominate there.
- CPU timings at B = 1 are only tens of microseconds and noisy (CV up to 1.31); from B = 4096 on, their CV is ≤ 0.07.

### 15.5 Findings and limitations (battery run)

The absolute numbers below are from the battery run. §15.8 gives the AC-verified values and findings, which take precedence.

1. **Crossover against the CPU reference only.** On both adapters and both workloads, the CPU reference is faster at B = 1 (22–72×) and B = 16 (2.5–4.1×). The GPU's end-to-end path is faster than the reference from B = 256 (3.3–6.4×), and up to 40–58× (RTX) and 33–40× (Intel) at B = 65536. These ratios compare against single-threaded reference JavaScript with per-call validation. The battery run had no lean baseline. The AC run's validation-free lean loop does not just narrow these ratios: it is faster than the GPU end-to-end path at every measured batch size (§15.8).
2. **Per-batch floor of about 0.7–0.85 ms in this run**, on both adapters. Host encode + submit (about 0.55 ms) and the completion round trip dominate it. GPU execution is 3.8 µs (RTX) or 32 µs (Intel) for one request.
3. **At large B, host decode dominates.** At B = 65536, `decodeResults`, which builds and freezes one object per result, takes about 13 ms. That is more than the RTX kernel (1.34 ms) and comparable to the Intel kernel (9.5 ms). The kernel is about 7× faster on the RTX than on the iGPU at large B: 20.5 ns versus 145 ns per request. This is an observation; the P3/P4 host was not changed in P5.
4. **Snapshot serialization dominates one-shot use.** `serializeTree` takes 48–75 ms, which exceeds CPU selection of the whole batch for B ≤ 256 and is comparable to it at B = 4096 (W1: 48 ms vs 54 ms; W2: 75 ms vs 70–77 ms). The GPU path pays off only when a snapshot is reused across many batches. Keeping the tree resident on the GPU and updating it there is future work (GPU expansion and backup), not part of Milestone 2.
5. **Submit → done is not kernel time.** It includes queueing and completion signalling; only the timestamp column is GPU execution. The production path never waits on `onSubmittedWorkDone`, so its end-to-end time is measured separately rather than summed from phases.
6. **Limitations.**
   - The run was on battery power. Power was recorded once, at the end, and not per adapter. Per-adapter power recording was added for the AC run (§15.7, §15.8).
   - There was one run per adapter. The runs were sequential, not interleaved, so slow drift between them is not controlled.
   - Only dawn.node was measured, not a browser.
   - Only one option set (Table 1, unvisited 0) was used.
   - Pipeline initialization was measured within one process; Dawn may cache compiled shaders across calls, so "warm" includes any such cache.
   - The benchmark device enables `timestamp-query` and disables timestamp quantization; the production `acquireSelectionDevice` does neither.

### 15.6 Test results after the battery benchmark (2026-11-12)

Run on 2026-11-12, after the battery benchmark, on Node 24.22.2 with npm 11.19.1. This is a historical record. The current totals are in §15.9.

| Command | Result |
|---|---|
| `npm run test:gpu` (`PCZ_GPU_EXPECT` = both adapters) | **Intel iGPU: PASSED, 112 of 112** (0 failed, 0 skipped, 0 todo). **RTX 5060: PASSED, 112 of 112** (0 failed, 0 skipped, 0 todo). Microsoft Basic Render Driver: REJECTED_SOFTWARE, never requested. Verdict PASS |
| G5, both adapters | 26,625 selections: 26,625 EXACT, 0 NEAR_TIE, 0 FAIL, as in P4 |
| G11 maximum ρ | RTX: q 0.1653, u 0.2334, score 0.2767. Intel: q 0.1860, u 0.2334, score 0.2120. Identical to §14 |
| G10 across adapters | 99 of 99 workloads with identical results; diagnostics identical in 88; no EXACT disagreement. Identical to §14 |
| `npm run check` | Typecheck and build pass; **698 of 698 tests in 38 files** (0 failed, 0 skipped). The benchmark file is not collected by `npm test` or by `vitest.gpu.config.ts` |
| `npm run typecheck:app` | Passes |
| `git diff --exit-code 182fd9b -- <frozen paths of §11>` | Exit 0, no change |
| `package.json` against 182fd9b | Only `webgpu` 0.6.2 (devDependency) and the `test:gpu` and `bench:gpu-select` scripts. `package-lock.json` keeps only the four P0 entries |

**Deviations.**
- The benchmark device differs from the production device: it requests `timestamp-query` and disables Dawn's timestamp quantization (§10 amendments).
- The planned 218-move workload was replaced by W2 (§10 amendments).
- The benchmark adds `vitest.gpu-bench.config.ts` and `test/gpu-bench/`, beyond the single script that §12 originally listed.
- `README.md` and `docs/PAPER_TRACEABILITY.md` were updated to describe Milestone 2's scope. Their earlier text said the project had no GPU code.

### 15.7 Methodology changes for the AC run (used in §15.8)

These changes were made after the battery run. They change neither the kernel, the host, the workloads, the request seed, the repetition schedule, nor any correctness rule.

**1. Lean CPU baseline, alongside the reference.** "CPU reference", the `selectPuctAction` loop above, is kept unchanged and still reported as `cpuMs`. "CPU lean" (`test/helpers/lean-select.ts`) is reported as `cpuLeanMs`.
- **What lean does per request:** only the kernel's work, in f64. It takes the exact integer visit sum n, computes q = (N = 0 ? unvisitedValue : W / N) and u = C[n] · ((P · S[n]) / (1 + N)) with Stage 1's grouping, and picks the argmax by score, then prior, then smaller move key. Its result goes into an `Int32Array`.
- **What the reference does in addition, per request:**
  - checks the PUCT options (`assertExplorationSchedule` twice and `assertUnitValue`);
  - runs `assertEdgeStats` twice per edge;
  - builds a duplicate-action `Set`;
  - runs `validatePriorDistribution`, including a mapped prior array;
  - computes `explorationCoefficient` (a `log1p`) and `Math.sqrt(n)`;
  - allocates one frozen `PuctScore` per edge and a frozen `PuctSelection`;
  - breaks ties with `compareMoveIds` string comparison.
- **What lean hoists out of the timer:** C[n] = `explorationCoefficient(schedule, n)` and S[n] = `Math.sqrt(n)` for n < L, computed with the Stage 1 functions as the GPU tables are, plus typed arrays of the snapshot's original f64 statistics. Validation is not repeated, because the snapshot already passed Stage 1's validators when it was serialized (§3.6).
- **Same semantics.** The same f64 operations in the same grouping give bit-identical scores. Move-key order equals `compareMoveIds` order (§3.4), so lean's pick equals `selectPuctAction(...).index` on every node.
- **How that is checked.**
  - `test/gpu-cpu/lean-select.test.ts` checks it on the G1 fixtures (including the exact-tie and one-ulp cases), every G4 schedule and visit total, wide nodes up to 4096 edges, and every expanded node of 23 real trees under the three G5 option sets.
  - The benchmark rechecks it on every request of the final repetition of each (workload, batch size) and fails on any mismatch. Earlier repetitions run the same deterministic code on the same requests.
- **Unchanged:** production CPU PUCT (`src/search`). Both CPU baselines remain single-threaded.

**2. Rotated measurement order.**
- **The rotation:** every repetition, warm-up included, runs the four measurements once (CPU reference, CPU lean, GPU end-to-end, GPU phases). The order comes from a Fisher–Yates shuffle with `createRng` (`test/helpers/bench-order.ts`).
- **The seed** of each (workload, batch size) is `2027 + 100003 · workloadIndex + B`.
- **Recorded in the JSON:** the seed and every warm-up and measured order.
- **Unchanged:** each method's timing boundary, the warm-up and measured repetition counts, and the one-shot measurement, which still runs after the rotated block.

**3. Per-adapter power state.** The runner reads the power state before and after each adapter's run, outside the benchmark process and all timing.
- **The AC source** is the Windows power API's AC line status (`SystemInformation.PowerStatus.PowerLineStatus`).
- **Recorded raw, never used to infer AC:** `Win32_Battery` (`BatteryStatus`, charge), the active power scheme from `powercfg /getactivescheme`, and, when `nvidia-smi` is present, the RTX's P-state, power draw and limit, SM clock and maximum, and temperature.
- **Labels:** an adapter is `AC-verified` only if both readings are `Online`. Any `Offline` reading makes it `battery`, and anything else is `unknown`.
- **Not recorded:** the Windows 11 power-mode overlay (for example "Best performance").

**4. Protection of saved reports.** In the AC run, `--out` refused a file that already existed when the runner started, so the battery JSON could not be overwritten. The final copy did not recheck, so a file created at that path during the run would have been replaced. §15.10 closes that gap for future runs. `PCZ_BENCH_SMOKE=1` exercises every code path with tiny repetition counts and refuses `--out`; its numbers are not benchmark results.

### 15.8 AC-verified results (primary)

`docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH_AC.json` (stamp `2026-11-15T04-33-39-422Z`, `smoke: false`) is the primary benchmark result of Milestone 2. It was produced by `npm run bench:gpu-select -- --out` with the §15.7 methodology. The battery report of §15.1–15.5 is kept unchanged for reference. This is still a **selection-only microbenchmark** (§15, §16.2).

**Environment.** The following are as in §15.1:
- the host, adapters, drivers, device features and limits, and the benchmark-only device settings (`timestamp-query`, quantization off);
- the workloads: W1 and W2, 801 expanded nodes each, 18,476 and 26,152 edges, identical upload bytes;
- the request seed (565 + B), the repetition schedule and the option set (Table 1, unvisited 0).

These differ from §15.1:
- **Runtime:** Node 24.22.3 (V8 13.6.233.17-node.63), dawn.node 0.6.2. No browser.
- **Method:** both CPU baselines (§15.7.1) and the rotated measurement order (§15.7.2), with order seed 2027 + 100003 · workload index + B.
- **Run order:** one process per adapter, sequential. The Intel iGPU ran 04:33:39–04:34:19 UTC, then the RTX 5060 ran 04:34:20–04:34:57 UTC. Microsoft Basic Render Driver: `REJECTED_SOFTWARE`, never requested.

**Power** (§15.7.3), read outside the benchmark process and all timing:
- **Labels:** both adapters `AC-verified`, with `PowerLineStatus` = Online before and after each adapter's run. The report-level label is `AC-verified`.
- **Raw readings, not used for the label:** `Win32_Battery.BatteryStatus` 2 with 100 % charge, and the power scheme "Balanced" at every reading.
- **RTX `nvidia-smi` snapshots** (SM clock maximum 3090 MHz):

  | When | P-state | SM clock | Power draw |
  |---|---|---|---|
  | Before the Intel run | P2 | 1447 MHz | 10.96 W |
  | After the Intel run | P8 | 180 MHz | 8.26 W |
  | Before the RTX run | P8 | 180 MHz | 8.19 W |
  | After the RTX run | P5 | 727 MHz | 9.55 W |

- **Not recorded:** GPU clocks during the timed region, any Intel GPU clock or power telemetry, and the Windows power-mode overlay. Clocks were not pinned.

**Correctness of what was timed.** As in the battery run:
- On both adapters, every (workload, batch size) had the instrumented and production paths bit-identical.
- Under the §7 rule, all **279,620** classified selections were **EXACT**, with **0 NEAR_TIE and 0 FAIL**. These are the final repetition: 69,905 per workload per adapter.
- On every one of those requests, the CPU reference pick equalled the GPU pick, and the lean pick equalled the reference pick.

**Fixed costs** (medians, with p10–p90 in brackets; ms)

| | RTX 5060 | Intel iGPU |
|---|---|---|
| Device acquisition, first in process (adapter + device) | 305 | 294 |
| `GpuSelector.create`, cold | 45.6 | 77.8 |
| `GpuSelector.create`, warm | 33.6 [31.5–34.7] | 38.9 [37.9–40.9] |
| First `select` after the cold create (1 request) | 6.52 | 4.71 |
| W1 serialize (CPU only) | 22.2 [15.6–32.1] | 16.3 [13.7–19.6] |
| W1 build tables (CPU only) | 0.0712 | 0.0626 |
| W1 upload, host / until queue idle | 0.826 [0.391–2.73] / 0.839 | 0.852 [0.295–2.99] / 0.863 |
| W2 serialize (CPU only) | 24.1 [20.8–27.7] | 22.6 [21.6–27.8] |
| W2 build tables (CPU only) | 0.0441 | 0.0457 |
| W2 upload, host / until queue idle | 1.16 [0.264–1.70] / 1.17 | 1.21 [0.255–1.45] / 1.22 |

**Selection latency.** Medians in ms, with p10–p90 in brackets. The columns measure different things and are not interchangeable:
- **CPU reference:** the Stage 1 `selectPuctAction` loop, with validation.
- **CPU lean:** `test/helpers/lean-select.ts`, without validation.
- **GPU end-to-end:** production `GpuSelector.select` on a resident snapshot.
- **Kernel:** the compute-pass timestamp only, which is not a latency any host path achieves.
- **One-shot:** serialize, build tables, upload and `select(B)`, with a fresh snapshot.
- **Ref / GPU and Lean / GPU:** that CPU median divided by the GPU end-to-end median. Below 1, the CPU is faster.
- **Throughput:** B / GPU end-to-end median.

**RTX 5060**

| Workload | B | CPU reference | CPU lean | GPU end-to-end | Kernel (timestamp) | Ref / GPU | Lean / GPU | GPU end-to-end throughput (req/s) | One-shot incl. serialize + upload |
|---|---|---|---|---|---|---|---|---|---|
| W1 | 1 | 0.0113 [0.00645–0.0184] | 0.0012 [0.0008–0.0038] | 0.354 [0.325–0.586] | 0.00378 | 0.032 | 0.0034 | 2.8 × 10³ | 20.7 |
| W1 | 16 | 0.0655 [0.0609–0.0931] | 0.0038 [0.00299–0.00723] | 0.266 [0.245–0.349] | 0.00374 | 0.246 | 0.014 | 6.0 × 10⁴ | 24.8 |
| W1 | 256 | 1.13 [1.11–2.23] | 0.0345 [0.0304–0.073] | 0.388 [0.302–0.798] | 0.00978 | 2.9 | 0.089 | 6.6 × 10⁵ | 16.6 |
| W1 | 4096 | 28.0 [19.3–32.8] | 0.568 [0.454–1.33] | 1.44 [0.839–2.37] | 0.0796 | 19.4 | 0.394 | 2.8 × 10⁶ | 18.8 |
| W1 | 65536 | 358 [306–389] | 8.06 [6.44–15.8] | 13.5 [9.65–17.0] | 2.14 | 26.6 | 0.598 | 4.9 × 10⁶ | 36.5 |
| W2 | 1 | 0.0101 [0.00871–0.0148] | 0.0008 [0.0004–0.0012] | 0.212 [0.192–0.344] | 0.00378 | 0.048 | 0.0038 | 4.7 × 10³ | 28.7 |
| W2 | 16 | 0.0830 [0.0808–0.0909] | 0.0037 [0.0032–0.0042] | 0.214 [0.203–0.263] | 0.00371 | 0.388 | 0.017 | 7.5 × 10⁴ | 31.9 |
| W2 | 256 | 1.63 [1.35–2.39] | 0.0531 [0.0397–0.0736] | 0.331 [0.252–0.697] | 0.0140 | 4.9 | 0.160 | 7.7 × 10⁵ | 27.6 |
| W2 | 4096 | 26.3 [23.7–35.6] | 0.722 [0.620–1.59] | 0.821 [0.660–1.62] | 0.0960 | 32.0 | 0.879 | 5.0 × 10⁶ | 28.9 |
| W2 | 65536 | 465 [432–513] | 9.68 [9.12–20.1] | 10.4 [9.07–19.0] | 1.88 | 44.7 | 0.930 | 6.3 × 10⁶ | 42.6 |

**Intel iGPU**

| Workload | B | CPU reference | CPU lean | GPU end-to-end | Kernel (timestamp) | Ref / GPU | Lean / GPU | GPU end-to-end throughput (req/s) | One-shot incl. serialize + upload |
|---|---|---|---|---|---|---|---|---|---|
| W1 | 1 | 0.0103 [0.00768–0.0122] | 0.00105 [0.0008–0.00303] | 0.305 [0.282–0.388] | 0.0307 | 0.034 | 0.0034 | 3.3 × 10³ | 22.2 |
| W1 | 16 | 0.0813 [0.0690–0.182] | 0.00455 [0.00328–0.0111] | 0.359 [0.277–0.734] | 0.0288 | 0.226 | 0.013 | 4.5 × 10⁴ | 17.1 |
| W1 | 256 | 1.15 [1.14–2.74] | 0.0340 [0.0305–0.0971] | 0.444 [0.355–1.05] | 0.0611 | 2.6 | 0.077 | 5.8 × 10⁵ | 19.1 |
| W1 | 4096 | 20.2 [17.9–27.9] | 0.594 [0.464–1.29] | 1.75 [1.46–2.21] | 0.525 | 11.5 | 0.339 | 2.3 × 10⁶ | 17.7 |
| W1 | 65536 | 356 [333–414] | 8.37 [7.35–13.4] | 18.0 [15.9–25.5] | 9.27 | 19.8 | 0.466 | 3.6 × 10⁶ | 36.3 |
| W2 | 1 | 0.0124 [0.00884–0.0254] | 0.0008 [0.0005–0.00173] | 0.381 [0.294–0.580] | 0.0306 | 0.033 | 0.0021 | 2.6 × 10³ | 27.7 |
| W2 | 16 | 0.0883 [0.0836–0.105] | 0.0038 [0.00296–0.00411] | 0.298 [0.273–0.365] | 0.0284 | 0.296 | 0.013 | 5.4 × 10⁴ | 23.9 |
| W2 | 256 | 1.49 [1.38–3.72] | 0.0446 [0.0398–0.0872] | 0.430 [0.346–0.648] | 0.0609 | 3.5 | 0.104 | 6.0 × 10⁵ | 25.6 |
| W2 | 4096 | 28.8 [25.0–41.1] | 0.725 [0.599–1.67] | 1.77 [1.38–2.39] | 0.533 | 16.2 | 0.408 | 2.3 × 10⁶ | 33.9 |
| W2 | 65536 | 474 [433–534] | 9.49 [8.39–18.9] | 17.8 [16.0–22.9] | 9.38 | 26.6 | 0.532 | 3.7 × 10⁶ | 50.0 |

In the JSON, `medianRatios` holds CPU / GPU ratios, which are the columns above. The older field `gpuOverCpuMedianRatio` is the inverse, GPU end-to-end / CPU reference.

**Phase breakdown, W1** (medians, ms; instrumented replica, so the medians do not sum exactly to the median total)

| Adapter | B | Encode + submit | Submit → done | Kernel (timestamp) | Readback | Decode | Instrumented total | Production end-to-end |
|---|---|---|---|---|---|---|---|---|
| RTX 5060 | 1 | 0.169 | 0.169 | 0.00378 | 0.0163 | 0.00285 | 0.365 | 0.354 |
| RTX 5060 | 4096 | 0.434 | 0.437 | 0.0796 | 0.0595 | 0.231 | 1.27 | 1.44 |
| RTX 5060 | 65536 | 0.540 | 3.24 | 2.14 | 0.466 | 6.86 | 10.6 | 13.5 |
| Intel iGPU | 1 | 0.178 | 0.148 | 0.0307 | 0.0160 | 0.00220 | 0.341 | 0.305 |
| Intel iGPU | 4096 | 0.418 | 1.01 | 0.525 | 0.0543 | 0.276 | 1.77 | 1.75 |
| Intel iGPU | 65536 | 0.569 | 10.1 | 9.27 | 0.648 | 5.11 | 17.3 | 18.0 |

**Findings**

1. **Against the Stage 1 CPU reference**, GPU end-to-end selection is faster only at sufficiently large batches.
   - The reference is faster at B = 1, where GPU end-to-end is 21–31× slower, and at B = 16, where it is 2.6–4.4× slower.
   - GPU end-to-end is faster from B = 256 (2.6–4.9×), then 11.5–32.0× at B = 4096 and 19.8–44.7× at B = 65536.
2. **Against the lean CPU baseline, GPU end-to-end selection is slower at every measured batch size**, on both adapters and both workloads.
   - Lean / GPU is 0.0021–0.0038 at B = 1, 0.013–0.017 at B = 16, 0.077–0.160 at B = 256, 0.339–0.879 at B = 4096 and 0.466–0.930 at B = 65536.
   - So even at B = 65536, lean is 1.08× (RTX, W2) to 2.15× (Intel, W1) faster.
   - The reference is 9.4–50.0× slower than lean (`cpuReferenceOverCpuLean`). Most of the reference-versus-GPU ratio therefore reflects Stage 1's per-call validation and allocation, not the PUCT arithmetic.
3. **Kernel-only time is not end-to-end latency.**
   - At B = 65536 the timestamped kernel takes 2.14 / 1.88 ms on the RTX (W1 / W2) and 9.27 / 9.38 ms on the Intel iGPU, against lean CPU at 8.06–9.68 ms.
   - The production path adds encode and submit, completion signalling, readback, and a decode of 4.61–6.86 ms at B = 65536 (W1 and W2, both adapters).
   - At B = 65536 the RTX kernel is 4.3× (W1) and 5.0× (W2) faster than the Intel kernel.
4. **Per-batch floor.** GPU end-to-end latency at B ≤ 16 is 0.212–0.381 ms. Kernel time at B = 1 is 3.8 µs on the RTX and 31 µs on the Intel iGPU.
5. **One-shot use is dominated by serialization.**
   - One-shot takes 16.6–50.0 ms, of which `serializeTree` is 16.3–24.1 ms and upload about 1 ms.
   - One-shot exceeds the CPU reference for B ≤ 256. It is comparable at B = 4096 (one-shot 17.7–33.9 ms against reference 20.2–28.8 ms) and far below it at B = 65536 (36.3–50.0 ms against 356–474 ms).
   - One-shot is slower than lean CPU (≤ 9.68 ms) at every batch size.
6. **Variability.**
   - Intel kernel timestamps had CV ≤ 0.103. RTX kernel timestamps were less stable: CV up to 0.773 (W2, B = 65536), and 0.518 at W1, B = 4096.
   - GPU end-to-end CV was 0.17–1.24, with p90 up to 2.36× the median.
   - CPU reference CV was ≤ 0.27 from B = 4096 and ≤ 0.11 at B = 65536.
   - Lean and reference timings at B = 1 are around a microsecond to tens of microseconds and noisy, with CV up to 1.28.

**AC and battery runs compared.** The two reports are **not a controlled comparison of power source or GPU clocks**, and no difference between them is attributed to AC power alone. Between them, these changed:
- the Node patch release (24.22.2 → 24.22.3);
- the methodology: four rotated measurements per repetition instead of a fixed order, and a second CPU baseline;
- the date and thermal state.

Neither run pinned or recorded CPU or GPU clocks during timing. The differences go in both directions:
- At B = 65536, the CPU reference medians are 2.4–2.6× lower in the AC run, and `serializeTree` is 2.2–3.3× faster.
- The RTX kernel is *slower* in the AC run at B = 65536: 2.14 ms against 1.343 ms for W1, and 1.88 ms against 1.347 ms for W2.
- The Intel kernel is nearly unchanged at B = 65536: 9.27 ms against 9.495 ms for W1, and 9.38 ms against 9.504 ms for W2.

The RTX was at P8 (180 MHz) immediately before its AC run, so its clock state during the run is unknown. The battery ratios of §15.4 and the AC ratios above should not be read as a power effect.

**Limitations.**
- There was one run per adapter. The runs were sequential, not interleaved, and clocks were not pinned.
- Only dawn.node was measured, not a browser.
- Only one option set was used.
- The benchmark device enables `timestamp-query` and disables timestamp quantization; the production device does neither.
- The report does not record a git commit or working-tree state, so it is tied to the code only through its methodology fields. Future reports record both (§15.10); this one is kept unchanged.
- Both CPU baselines are single-threaded JavaScript, with no workers and no SIMD.

### 15.9 Current test results

| Command | Result |
|---|---|
| `npm run check` (typecheck, build, CPU suite including `test/gpu-cpu`; Node 24.22.3, after the §15.10 changes) | Exit 0. **719 of 719 tests in 40 files** passed. Before §15.10 added 15 tests and 1 file, the CPU suite was 704 of 704 in 39 files |
| `npm run typecheck:app` | Exit 0 |
| `npm run test:gpu` (report `2026-11-15T19-42-47-646Z`, Node 24.22.3, after the §15.10 changes) | **Intel iGPU: PASSED, 112 of 112. RTX 5060: PASSED, 112 of 112** (0 failed, 0 skipped, 0 todo on each), both on d3d12, requested with `backend=d3d12` and recorded by PF-1. Microsoft Basic Render Driver: REJECTED_SOFTWARE, never requested. No adapter REJECTED_BACKEND. Verdict PASS. The earlier report `2026-11-15T04-40-24-719Z` gave the same results below |
| G3 and G7, per adapter, under the all-EXACT rule of §15.10 | G3: 2502 selections, **2502 EXACT**. G7: 26 selections, **26 EXACT**. 0 NEAR_TIE, 0 FAIL |
| G5, per adapter | 26,625 selections (8875 expanded nodes of 74 trees × 3 option sets): **26,625 EXACT, 0 NEAR_TIE, 0 FAIL** |
| G5 negative controls, per adapter | M1 36 of 26,625 FAIL; M2 1552 of 8875; M6 26,510 of 26,625 |
| G11 maximum ρ | RTX: q 0.1653, u 0.2334, score 0.2767. Intel: q 0.1860, u 0.2334, score 0.2120. Identical to §14 |
| G10 across adapters | **99 of 99 workloads with identical selection results**; diagnostics identical in 88 (§14); no EXACT disagreement |
| `git diff --exit-code 182fd9b -- <frozen paths of §11>` | Exit 0, no change |

The GPU suite report lives in the gitignored `node_modules/.cache/pcz-gpu/`, so it is not part of the repository.

### 15.10 Enforcement and provenance changes after the AC run (2026-11-15)

These close five gaps between this specification and the tests or runners. None changes the kernel, the host code, the CPU oracle, Stage 1, `app/`, a bound, the §7 rule, or the benchmark's measurement. Both saved benchmark reports are unchanged. The §15.9 results were produced after these changes.

1. **G3 and G7 require EXACT (§7.4, §9.3).** The real-tree cases of G3 and the 218-move position of G7 asserted only zero `FAIL`, so a `NEAR_TIE` would have passed. They now use `expectAllExact` (`test/gpu/harness.ts`): zero `FAIL`, zero `NEAR_TIE`, and every classified selection `EXACT`. G1 and G2 still assert their predicted classes, which include the near-ties by construction listed in §9.3 and in G2's case table.
2. **Backend allowlist (§8).** `scripts/run-gpu-tests.mjs` rejects any listed adapter whose backend is not d3d12, vulkan or metal as `REJECTED_BACKEND` and never requests it. The harness requests each adapter with Dawn's `backend=` option, so it is on that backend. `GPUAdapterInfo` exposes no backend in dawn.node 0.6.2, so this is enforced at the request, not read back; §8 states the limitation. `test/gpu-cpu/bench-support.test.ts` checks that the runner and the harness use the same allowlist.
3. **`--out` (§15.7 item 4).** A missing or empty value, a value that starts with `-`, and a repeated `--out` exit 2 before any work. The start-up existence check is kept. The final copy now uses `COPYFILE_EXCL`, so it can never replace a file, including one created during the run. If the copy is refused, the report stays in the cache and the runner exits nonzero.
4. **EXP-1 (§9.1).** The import check now covers static, type-only, re-export, side-effect, dynamic, `require` and worker-URL references, resolves relative specifiers against the importing file, and fails on a dynamic import whose argument is not a literal. Positive and negative examples test the detector itself.
5. **Git provenance (benchmark runner).** Each new report has a `git` field, recorded at the start and the end of the run, outside all timing:
   - `head` and `branch`, and `dirty` with the number of changed files;
   - `files`: every path whose working-tree content differs from HEAD, plus untracked files not ignored by `.gitignore`, each with the SHA-256 of its bytes (`deleted` if absent);
   - `fingerprint`: SHA-256 over the sorted path and hash lines, or `clean`. It does not depend on the index, timestamps or listing order;
   - `unchangedDuringRun`: whether HEAD and the fingerprint agree at start and end. The runner warns when they do not.

   Ignored files, such as `node_modules`, are not covered; `package-lock.json` is tracked, so dependency changes are. The two saved reports predate this and have no `git` field.

## 16. Milestone 2 traceability

### 16.1 Requirements → evidence

| Requirement | Criterion (§11) | Evidence | Status |
|---|---|---|---|
| R1 Kernels | The kernel compiles with zero messages for both `DIAG` values; PF-6 | P2 compile check; PF-6 on both adapters (§14) | Met |
| R1 | Reads tree buffers only, no atomics, writes only its own slot | §5 properties; G9 byte-equality after 1,000 dispatches; usage without `COPY_DST` | Met |
| R1 | 1 to more than 65535 requests, with a 2D grid | G6 up to 200,000 requests (65535 × 4); benchmark up to 65536 (65535 × 2) | Met |
| R1 | G1–G4, G6 and G8 pass; their mutants fail | §14 | Met |
| R2 Tree | §3 layout verified on hardware | PF-6 | Met |
| R2 | Move-key order isomorphism proven and tested | §3.4; SER-1, SER-1b, G2b | Met |
| R2 | SER-2 to SER-4, TBL-1–5, G9 and EXP-1 pass | CPU suite; §14 | Met |
| R3 Comparisons | G1–G11 on real hardware; every unambiguous case EXACT; every NEAR_TIE in A; zero FAIL | §14, 112 of 112 per adapter; reruns in §15.6 (2026-11-12) and §15.9 (2026-11-15) | Met |
| R3 | Every ρ ≤ 1 | G11 maximum ρ: 0.277 (RTX), 0.233 (Intel) | Met |
| R3 | Every mutant fails its target | §14 negative controls | Met |
| Adapters | ≥ 1 PASSED, none FAILED or CRASHED; RTX 5060 and Intel iGPU both attempted | §14, §15.6, §15.9 | Met |
| Benchmark (§10) | Selection only; batch sizes {1, 16, 256, 4096, 65536}; upload, GPU time, dispatch and readback, and CPU reported separately; JSON with adapter details | §15.8 and `docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH_AC.json` (primary, AC-verified); §15.1–15.5 and `docs/benchmarks/MILESTONE2_GPU_SELECT_BENCH.json` (battery, kept for reference) | Met, with the §10 amendments |
| Repository | `npm run check` passes; frozen paths unchanged since 182fd9b; `package.json` changes only by `webgpu`, `test:gpu` and `bench:gpu-select` | §15.6; `npm run check`, `typecheck:app` and the frozen paths rechecked in §15.9 | Met |

### 16.2 Not claimed by Milestone 2

- **No MCTS or full-search acceleration, and no full-engine speedup.** Only single-node selection on an immutable snapshot is implemented and measured. There is no full GPU MCTS.
- **No GPU speedup over the lean CPU baseline.** In the AC-verified run, GPU end-to-end selection is faster than the Stage 1 reference loop only from B = 256, and slower than lean CPU selection at every measured batch size (§15.8).
- **No GPU expansion, GPU backup, virtual loss, or full-tree descent.** A result's `child` link is returned but never followed.
- **No PMCTS** mechanisms (M1–M7 in `docs/PAPER_TRACEABILITY.md`), and no reproduction of PMCTS in whole or in part.
- **No GPU `Search` backend.** `PuctParams.backend` and the engine contract are unchanged. `src/gpu/` is not exported through `src/index.ts` (EXP-1), although `npm run build` emits `dist/gpu/*`, which the package's missing `exports` map leaves deep-importable (§1).
- **No browser or gameplay integration.** `app/` does not import `src/gpu/`, and no browser was benchmarked.
- **No multi-threaded or SIMD CPU baseline.** Two single-threaded CPU baselines are reported: the Stage 1 reference, with per-call validation, and the lean loop, without validation (§15.7). The battery run has only the reference.
