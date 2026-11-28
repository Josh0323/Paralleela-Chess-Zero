# Milestone 3 Phase A: GPU-Resident Batched Descent with Virtual Loss

Status: **approved (§16 decisions approved); Revision 1 (§17, numerical ambiguity resolution) approved for implementation.** This document is normative for the Phase A files listed in §12 and §17.9. A change to any rule here needs a reviewed revision of this document first. Where §17 and an earlier section disagree, §17 governs.

**Relationship to Milestone 2.**
- This document **supersedes** `docs/MILESTONE2_GPU_SELECTION_SPEC.md` only where §2.3 says so, and only for the new Phase A code.
- The Milestone 2 document is not edited. It stays normative for the Milestone 2 code (`GpuSelector` and its snapshot path), which is not changed.
- References of the form "M2 §n" point into that document.

**Motivation.**
- `docs/MILESTONE3_STEP0_FINDINGS.md` shows that selection is ≤ 1.4 % of live batch time (≤ 3.8 % upper bound).
- Phase A is therefore a **correctness deliverable**. **No speedup is claimed, measured as a goal, or implied.**

## 1. Scope

### 1.1 Requirements

| | Requirement |
|---|---|
| A1 | A GPU-resident, mutable, indexed tree arena, mirrored from the CPU search tree |
| A2 | A WGSL kernel that performs the **gather phase** of one `BatchedMcts` batch: up to B sequential root-to-leaf walks with virtual-loss-adjusted PUCT selection, collision detection and terminal-child detection |
| A3 | `GpuBatchedMcts`: a batched search that uses A2 for every walk and the existing CPU code for everything else, and whose results equal `BatchedMcts` (§9) |
| A4 | Correctness comparisons on real WebGPU hardware: G12–G16 (§13), with G1–G11 kept passing |

### 1.2 GPU-resident descent is not fully GPU-resident MCTS

| Component | Where it runs in Phase A | What may be claimed |
|---|---|---|
| Tree statistics and structure | CPU objects are **authoritative**. The GPU holds a mirror (§3) | "GPU-resident mirror", validated by G15 |
| Selection, virtual loss, descent, collision and terminal-child detection | **GPU** (A2) | Validated by G12–G14 and G16 |
| Chess rules (`play`, `status`, legal moves) | CPU (`ChessState`, chess.js) | **Nothing on the GPU** |
| Leaf evaluation / inference | The `Evaluator` passed in (ORT or synthetic), outside this module | **Nothing on the GPU** from this module |
| Expansion (node creation, priors) | CPU (`expandedNode`, `terminalNode`), then mirrored | **Not on the GPU** |
| Backup | CPU (`backupPath`, f64), then mirrored | **Not on the GPU** |
| Root move choice and reporting | CPU (`src/mcts/report.ts`) | Not on the GPU |

Wording rule: documents, comments and reports say **"GPU-resident descent"** or **"GPU gather"**. They never say "GPU MCTS", "GPU search" or "GPU backend" without that qualification.

### 1.3 Out of scope

- Phase B (any performance work) and any speedup claim.
- UI, `app/` or engine-contract integration (`PuctParams.backend` stays unchanged).
- Evaluator or ORT changes, including batch padding.
- GPU expansion, backup, chess rules or inference.
- Multi-workgroup or speculative-parallel walks.
- Browser execution.
- Transposition tables (the tree stays a tree, as with `BatchedMcts`).

## 2. Baseline, dependencies and preserved code

### 2.1 Dependency on `b433cb1`

- `BatchedMcts`, `createBatchedPuctSearch`, `readEvaluations`, `expandedNode`, `terminalNode` and `BatchTrace` exist only on `origin/feat/batched-puct` @ `b433cb1` (Josh0323, **not merged** into `main`).
- Phase A is built on a branch that contains `b433cb1` unchanged. The default base is `b7104e9`, which contains it.
- Nothing is merged, rebased or pushed under this spec.
- Every Phase A report records `git merge-base --is-ancestor b433cb1 HEAD`.
- If `feat/batched-puct` is rebased or amended before merging, Phase A is re-based onto the merged commit in a separate, approved step, and G16 is rerun.

### 2.2 Must stay unchanged (acceptance R-1, §14)

- `git diff --exit-code b7104e9 -- src/chess src/search src/mcts src/engine src/index.ts app` must be empty. The search, chess and evaluator code is reused, never edited.
- These Milestone 2 files stay byte-identical to `b7104e9`:
  - `src/gpu/{errors,layout,move-key,snapshot,tables,select.wgsl,device,upload,select}.ts`;
  - `docs/MILESTONE2_GPU_SELECTION_SPEC.md` and `docs/benchmarks/**`;
  - `test/gpu/*`, `test/gpu-cpu/*`, `test/helpers/*` and `test/gpu-bench/*`, as they exist at `b7104e9`;
  - `scripts/run-gpu-tests.mjs` and `vitest.gpu.config.ts`.
- New files are added beside them (§12). G1–G11 and the CPU suite must still pass unchanged.
- No new dependency. `package.json` is unchanged; `npm run test:gpu` already discovers new `*.gpu-test.ts` files.

### 2.3 What this document supersedes, for Phase A code only

| M2 rule | Phase A rule |
|---|---|
| §1 out of scope: virtual loss, concurrent mutation, full-tree descent | In scope as defined here. GPU backup and expansion stay out of scope |
| §3.2 tree buffers written once, with no `COPY_DST` | The arena's `nodes` and `edges` have `COPY_DST`. Only the host writes them (§3.4); the kernel binds them read-only |
| §3.3 breadth-first node order | Allocation (append) order, root = 0 (§3.2) |
| §3.6 N, `visitSum` ≤ 2^24 − 1 | The same bound for N + k and Σ(N + k) including virtual loss k (§3.5) |
| §4 n = Σ N | n′ = Σ (N + k), exactly as Stage 1 computes it from virtual-loss-adjusted statistics (§4) |
| §6.3 τ | τ′ with virtual-loss terms (§8.2). It reduces to M2 τ when k = 0 |
| §7 one selection | Applied per descent step, plus walk- and search-level classes (§8.3) |

## 3. Tree arena (A1)

### 3.1 Ownership

- **The CPU tree is authoritative.** Values are the `TreeEdge.stats` f64 objects, the `SearchNode` objects and the `ChessState`s, exactly as in `BatchedMcts`.
- `GpuTreeArena` owns:
  - a CPU byte mirror (`Uint8Array` node and edge arrays);
  - the GPU buffers;
  - the CPU-only maps `SearchNode → node index`, `TreeEdge → edge slot` and the reverse.
- Only `GpuTreeArena` writes the GPU tree buffers, always through `queue.writeBuffer` from the byte mirror.
- The kernel never writes `nodes`, `edges` or `tables`.
- The GPU values are always `Math.fround` of the CPU f64 values. There is no value that exists only on the GPU, except the per-batch virtual-loss counts (§3.3), whose authoritative copy is also on the CPU.

### 3.2 Layout

- `NodeHeader` (32 bytes) and `EdgeRecord` (20 bytes) are **exactly** M2 §3.1, with the same constants from `src/gpu/layout.ts`, including flag semantics and `moveKey` encoding (M2 §3.4).
- **Node index:** allocation order. Root = 0; nodes are appended when committed (§6.4).
- **Edge slots:** each expanded node's edges are appended contiguously at creation, in `legalMoveIds()` order. So `localIndex` equals the Stage 1 `PuctSelection.index` and the `ExpandedNode.edges` index.
- **Mirrored fields:**
  - `visitSum` = `parentVisitCount(edges)`;
  - `totalValue` = `fround(W)`, `visits` = N;
  - `child` = the child node index, or `NONE` exactly when N = 0 (M2 invariant I2 holds after every commit);
  - `parentNode`, `parentEdgeLocal` and `depth` as in M2.
- Terminal nodes have `kind = 1` and `edgeCount = 0`. Their value stays on the CPU.

### 3.3 Additional buffers

| Buffer | Type | Contents | Usage |
|---|---|---|---|
| `vl` | `array<u32>`, one per edge slot | Virtual-loss count k of the current batch | `STORAGE \| COPY_DST \| COPY_SRC` |
| `walks` | `array<WalkRecord>` (16 bytes) | Per walk: `pathStart`, `pathLength`, `leafSlot`, `kind` (0 `LEAF`, 1 `TERMINAL_CHILD`) | `STORAGE \| COPY_SRC` |
| `paths` | `array<u32>` | Edge slots of all walks, root first | `STORAGE \| COPY_SRC` |
| `status` | `DescentStatus` (16 bytes) | `code`, `walksProduced`, `failNode`, `failDetail` | `STORAGE \| COPY_SRC` |
| `params` | uniform, 32 bytes | `nodeCount`, `edgeCount`, `tableLength`, `want`, `maxDepth`, `pathCapacity`, `unvisitedValue` (f32), pad | `UNIFORM \| COPY_DST` |
| `diag` | `array<f32>` | q, u and score per (step, edge) when `DIAG` is on; 16 bytes otherwise | `STORAGE \| COPY_SRC` |
| `tables` | M2 §3.5 | C and S, rebuilt as a new immutable buffer through `uploadSelectionTables` when the length grows (§3.5) | M2 |

- That is 8 storage buffers and 1 uniform buffer, which fits the default limits (8 storage buffers per stage).
- PF-6-style layout checks (DSC-2) verify the struct sizes on hardware.

### 3.4 Writes, and when they happen

The arena writes GPU buffers only at the four sync points of §6. Writes are coalesced into dirty byte ranges of the mirror. WebGPU queue order guarantees that each write is visible to every later dispatch.

### 3.5 Bounds and capacity (checked on the host before a batch starts)

| Quantity | Bound | Error code |
|---|---|---|
| N + k per edge; Σ (N + k) per node | ≤ 2^24 − 1, so `f32` conversions and table indices stay exact (M2 A5) | `bound-exceeded` |
| Node count / edge count | ≤ 2^24 / ≤ ⌊`maxStorageBufferBindingSize` / 20⌋ | `capacity-exceeded` |
| Batch size B | 1..256 in Phase A | `invalid-options` |
| `maxDepth` | 1..1024, default 256; a walk deeper than this is a `DEPTH_OVERFLOW` failure | `invalid-options` / §7 |
| `pathCapacity` | ≥ B · `maxDepth` | host-computed |
| Table length L | ≥ rootVisitSum + B + 1 before every batch. The root's n′ is the largest in the tree and grows by at most B per batch. Grown by doubling, capped at 2^20 (M2 §3.6) | `bound-exceeded` |
| Table values | M2 §3.6 underflow and overflow rules | M2 codes |
| Arena growth | Before each batch, ensure room for B nodes and B × 218 edges (218 is the most legal moves in chess). If short, allocate buffers at 2× capacity, write the whole mirror, and destroy the old buffers after the next readback resolves | — |

**No capacity failure can occur after a batch's first GPU write.** Every check runs first.

## 4. Virtual-loss-adjusted PUCT selection

For an edge with CPU statistics (P, N, W) and batch virtual-loss count k ≥ 0, Stage 1 `applyVirtualLoss` (`src/search/edge.ts:107`) gives (P, N′ = N + k, W′ = W − k). `BatchedMcts.#walk` then calls `selectPuctAction` on the adjusted list (`src/mcts/batched.ts:199-220`). The GPU computes the same quantities in f32 from the mirror:

1. `n′ = Σ_b (visits_b + vl_b)`, an exact `u32`. This equals Stage 1's `parentVisitCount` of the adjusted list. The kernel separately checks `Σ visits_b == visitSum`; a mismatch is `VISIT_SUM_MISMATCH`.
2. For each edge: `N′ = visits + vl`, as an exact u32 converted to f32 exactly.
   - `q = (N′ == 0) ? unvisitedValue : (totalValue − f32(vl)) / f32(N′)`.
   - The unvisited test uses **N′, not N**. An edge with N = 0 and k ≥ 1 has q = −k/k = −1, as on the CPU.
   - When k = 0 the subtraction is skipped. `totalValue − 0.0` is exact anyway; skipping it keeps the M2 expression bit-identical.
3. `u = C[n′] · ((P · S[n′]) / (1 + f32(N′)))`, the M2 grouping with N′ and n′.
4. `score = q + u`, and the argmax uses M2's strict order: larger score, then larger prior, then smaller `moveKey`.

## 5. One batch: sequential dependencies (A2, A3)

### 5.1 The CPU semantics being reproduced

`BatchedMcts.runBatch` (`src/mcts/batched.ts:143-196`) gathers walks **in order**. Walk i is selected with the virtual losses of every earlier *pending* walk in the batch, and with the statistics as updated by every earlier *terminal* commit in the batch.

- **Terminal child already in the tree:** commit its backup immediately, count a terminal, and continue gathering.
- **Leaf edge already holding virtual loss:** set `collided` and stop gathering.
- **Otherwise:** `state = parent.play(action)`, then `status()`.
  - If terminal: create the terminal node, commit immediately, count a terminal, and continue.
  - Otherwise: the walk becomes pending, and every edge on its path gets k += 1.
- The loop continues while pending + terminals < size. Then one evaluator call is made, nodes are expanded, and all pending walks are committed in order.

Walk i + 1 therefore depends on walk i. Walks are **never** computed in parallel with each other. GPU parallelism is only across a node's edges (256 threads, as in M2).

### 5.2 Kernel (one dispatch = one round)

One dispatch is `dispatchWorkgroups(1)` with workgroup size 256. Given `want` (≥ 1), the kernel runs walks w = 0, 1, … in order. For each walk it starts at the root and repeats:

1. Thread 0 loads the node header. `INVALID_NODE`, `TERMINAL` (a terminal node reached as the current node cannot happen and is a failure) and `EMPTY_NODE` are failures. The result is made uniform with `workgroupUniformLoad`.
2. All threads compute n′ and the visit-sum check (parallel sum, M2 reduction). The kernel checks n′ < L (`TABLE_RANGE`).
3. All threads score their edges (§4) and reduce with M2's `better()` (M2 §5).
4. Thread 0 appends the chosen slot to `paths`, stopping with `PATH_OVERFLOW` or `DEPTH_OVERFLOW` when out of room, and reads `child`:
   - **`child == NONE`** (an unexpanded leaf edge):
     - If `vl[slot] > 0`: status `COLLISION`, discard this walk, **stop**.
     - Otherwise: write `WalkRecord(LEAF)`, add 1 to `vl` for every slot on the walk's path, increment `walksProduced`, and start the next walk. If `walksProduced == want`, status `FULL`, **stop**.
   - **`nodes[child].kind == 1`** (a terminal child): write `WalkRecord(TERMINAL_CHILD)` without touching `vl`, status `TERMINAL_CHILD`, **stop**.
   - **Otherwise:** descend into `child`.

**Memory and control rules.**
- Only thread 0 writes storage.
- Each `vl` update is followed by `storageBarrier()` and `workgroupBarrier()` before any thread reads `vl` again.
- Every barrier is in workgroup-uniform control flow; the loop flags pass through `workgroupUniformLoad`.
- There are no atomics.

These rules make one round deterministic and a pure function of (arena, `vl`, `tables`, `params`).

### 5.3 Host round loop (`GpuBatchedMcts.runBatch`)

```
reset: CPU virtual map := ∅; zero vl for the slots touched by the previous batch
while pending + terminals < size and not collided:
  dispatch one round with want = size − pending − terminals; await the readback of status, walks and paths
  for each walk record r, in order:
    structurally validate r (§7.2)
    if r.kind == TERMINAL_CHILD:
      commit the terminal backup (the BatchedMcts code path); mirror it (§6); terminals++
      → end of this round's records
    else:  // LEAF
      state = parent.play(action); status = state.status()
      if status is terminal:
        terminalNode, commit, mirror (§6); terminals++
        rewrite vl from the CPU virtual map (this removes walk r's +1, and every later record's)
        discard all later records → end of this round
      else: pending.push(r); CPU virtual map += r's path
  if the round's status is COLLISION and no record was discarded: collided = true
evaluate the pending states (readEvaluations) → expandedNode → commit all pending walks in order → mirror (§6)
```

**Equivalence argument.**
- Within a round, while no terminal event occurs, the GPU sees exactly the statistics and virtual-loss counts that `BatchedMcts` would see for the same walks.
- A terminal event (an existing terminal child, or a new terminal leaf) changes statistics. That is why it ends the round: the host commits it and restarts from exactly the CPU's state.
- A collision found after a discarded record is not acted on. The next round re-detects any genuine collision.
- So, given STRICT selections (§8.3), the sequence of pending walks, terminal commits, the `collided` flag and the `BatchTrace` equal `BatchedMcts`'s.
- The number of rounds per batch is at most 1 + the number of terminal events in the batch.

## 6. CPU/GPU synchronization and consistency

| Sync point | Direction | Content |
|---|---|---|
| S1: batch start | CPU → GPU | Zero the `vl` slots touched in the previous batch. Grow tables or arena if needed (§3.5) |
| S2: per round | GPU → CPU | One `mapAsync` readback of `status`, the `walks` prefix and the `paths` prefix (and `diag` in tests) |
| S3: after a terminal commit | CPU → GPU | Edge stats (W, N) of the committed path; `visitSum` of every node on it; any new terminal node and its `child` link; `vl` rewritten from the CPU virtual map |
| S4: after the batch commit | CPU → GPU | All changed edge stats and `visitSum`s; new expanded nodes with their edges (P = `fround(prior)`, W = 0, N = 0, `child = NONE`, flags as M2 §3.1); `child` links |

**Consistency invariant (G15).**
- After S1, S3 and S4, the GPU `nodes`/`edges` bytes equal the CPU byte mirror over `[0, count)`.
- The mirror decodes to a tree whose structure and `fround` values equal the CPU tree. ARENA-1 checks this on the CPU against an independent encoding via `serializeTree`, modulo node order.
- At S1, every `vl` slot is 0.
- At any time, `vl` equals the CPU virtual map once S3 has run.

No CPU tree mutation happens while a round is in flight. The host awaits S2 before touching the tree.

## 7. Responsibilities and failure handling

### 7.1 Responsibilities

| Step | Owner | Code reused unchanged |
|---|---|---|
| Root creation, root evaluation | CPU | `prepareNode` |
| Gather walks | GPU (§5.2), validated by the CPU | — |
| `play`, `status`, terminal detection of new leaves | CPU | `ChessState` |
| Evaluation and its validation | CPU | `readEvaluations` (the same errors as `BatchedMcts`) |
| Expansion | CPU | `expandedNode`, `terminalNode` |
| Backup and commit | CPU (f64) | `backupPath`, with the same staged ordering as `BatchedMcts.#commit` |
| Reporting | CPU | `src/mcts/report.ts` |

### 7.2 Structural validation of every walk record (production, cheap)

- The path starts at the root.
- Each slot lies in the current node's edge range.
- Each non-final slot's `child` is the next node.
- A `LEAF` record ends at a `child == null` edge with CPU virtual-loss count 0.
- A `TERMINAL_CHILD` record ends at a terminal child.
- `pathLength ≥ 1`.

Any violation is `GpuDescentError('invalid-walk')`. Numerical admissibility (§8) is checked by the tests only.

### 7.3 Failures

| Failure | Effect |
|---|---|
| Evaluator throws or returns invalid output | Exactly as in `BatchedMcts`: `MctsError` `evaluator-failed` / `invalid-evaluation`. Pending walks are not committed; terminal commits already made in the batch remain, as in `BatchedMcts`. The mirror is consistent and `vl` is reset at the next S1, so the search stays usable |
| Kernel failure status (`INVALID_NODE`, `TERMINAL`, `EMPTY_NODE`, `VISIT_SUM_MISMATCH`, `TABLE_RANGE`, `DEPTH_OVERFLOW`, `PATH_OVERFLOW`), invalid walk, WebGPU validation or OOM error (error scopes), device loss, `mapAsync` failure | `GpuDescentError` with a matching code. The search becomes **poisoned**: every later `runBatch` throws `gpu-failed`. Read-only reporting still works on the CPU tree, which is consistent. Equivalence after a failure is not claimed |
| Bound or capacity violation (§3.5) | Thrown before any write of the batch. The search is unchanged and still usable |
| Reentrant `runBatch` | `MctsError('reentrant-call')`, as in `BatchedMcts` |
| `dispose()` | Destroys the arena buffers; later calls throw `disposed` |

## 8. Numerical equivalence and tie-breaking

### 8.1 Oracle

- At every descent step, the oracle is Stage 1 `selectPuctAction` on the **CPU's** virtual-loss-adjusted f64 statistics of that node. That is exactly the call `BatchedMcts.#walk` makes, given the CPU virtual map at that point.
- The test helper `descent-reference.ts` (§12) reproduces `#walk` with the exported Stage 1 functions.
- REF-1 proves the helper faithful: over full searches, its gather equals `BatchedMcts`'s recorded evaluator calls and traces.

### 8.2 Error bound τ′ (frozen at approval)

Notation is M2 §6: u = 2^−24, η = 2^−126, and assumptions A1–A7. For edge j with k_j = 0, **τ′_j = τ_j** (M2 §6.3), because the expression is identical. For k_j ≥ 1, define W̃ = `fround(W)`. The GPU computes D = fl(W̃ − k) and q₃₂ = fl(D / N′). The oracle computes q₆₄ = fl₆₄(fl₆₄(W − k) / N′).

- **Absolute error of D:** ≤ u·|W| + u·|W − k| + 2η, to first order. The first term comes from rounding W, the second from the subtraction, the last from flushing.
- **The q bound:** with the M2 division term (5u) and the oracle's two f64 roundings,
  **|q₃₂ − q₆₄| ≤ 6.05u·|q₆₄| + 1.01u·|W|/N′ + 3.02η.**
- The u term has the M2 form with integer inputs N′ and n′, so **K_u = 11.1u** and A_u are unchanged, with C₃₂ = C₃₂[n′] and S = S₃₂[n′].

**τ′_j = 7.06u·|q₆₄,j| + 1.02u·|W_j|/N′_j + 11.1u·u₆₄,j + (5.2 + 1.03·C₃₂·(S + 2))·η   (k_j ≥ 1)**

- The constants are first-order coefficients rounded up, as in M2 §6.3.
- The diagnostic ratio ρ = |x₃₂ − x₆₄| / bound must be ≤ 1 for q, u and score at every diagnosed step (G13). Any ρ > 1 is a failure, investigated as a modelling or implementation error.
- These constants change only through a revised written derivation here, never by fitting to data.

### 8.3 Classification

**Per step.** Apply M2 §7.2–§7.3 to the adjusted statistics, with τ′ in place of τ. "Structurally tied" additionally requires equal k. That gives `EXACT`, `NEAR_TIE` (g in the admissible set A) or `FAIL`. Integer outputs must match exactly: `localIndex`, `edgeSlot`, `child` and n′.

**Per walk and per search.**
- **STRICT:** every step has g = b, so the GPU path equals the CPU path.
- **ADMISSIBLE-DIVERGENT:** some step is a `NEAR_TIE` with g ≠ b, so the paths differ legitimately.
- **FAIL:** any step is `FAIL`.

**Search-level comparison.**
- Only a STRICT search can be compared with `BatchedMcts` by identity.
- An admissible-divergent search is checked step by step: the reference follows the GPU's admissible choices, applying the same CPU commits. It is not compared with `BatchedMcts` by identity.

## 9. Concurrency guarantees

- One `runBatch` is in flight per search (`reentrant-call`). Within a batch, rounds are strictly sequential.
- One dispatch uses one workgroup. Tree and table buffers are bound read-only. Only thread 0 writes storage, and there are no atomics, so a round is deterministic (G16 repeats it 3 times, bit-identical).
- Several `GpuBatchedMcts` instances may share one device. Each owns its own arena, tables and output buffers; nothing mutable is shared.
- A device is not shared across JS workers.
- **Watchdog bound:** a round performs at most `want · maxDepth` descent steps (≤ 256 · 1024). Observed rounds must finish far below the OS GPU timeout. G13 records the maximum round time as a diagnostic, not a performance claim.

## 10. Public surface (internal module)

```ts
// src/gpu/gpu-batched.ts — not exported from src/index.ts (EXP-1 still holds)
class GpuBatchedMcts {
  static create(rootState: ChessState, evaluator: Evaluator,
                options: { puct: PuctOptions; batchSize: number },
                gpu: { device: GpuDeviceLike; maxDepth?: number; initialCapacity?: { nodes: number; edges: number } }): Promise<GpuBatchedMcts>;
  runBatch(limit?: number): Promise<BatchTrace>;   // same contract as BatchedMcts.runBatch
  readonly simulations: number;
  describe(...); rootStatistics(...); visitDistribution(...); greedyAction(...);  // delegated to src/mcts/report.ts
  dispose(): void;
}
```

For the tests, the creation path also accepts `{ kernelSource }` for mutants (§13.3) and an `onRound` hook that exposes each round's raw records and diagnostics. Neither is used in production.

## 11. Kernel bindings (group 0)

| Binding | Variable | Access |
|---|---|---|
| 0 | `nodes` | `storage, read` |
| 1 | `edges` | `storage, read` |
| 2 | `tables` | `storage, read` |
| 3 | `vl` | `storage, read_write` |
| 4 | `params` | `uniform` |
| 5 | `walks` | `storage, read_write` |
| 6 | `paths` | `storage, read_write` |
| 7 | `status` | `storage, read_write` |
| 8 | `diag` | `storage, read_write` |

**Shared code.** `better()` and the q, u and score expressions for k = 0 are textually identical to `SELECT_WGSL` (M2 §5). DSC-1 asserts this; `select.wgsl.ts` itself is not modified.

**Status codes:**

| Code | Meaning |
|---|---|
| 0 | `FULL` |
| 1 | `COLLISION` |
| 2 | `TERMINAL_CHILD` |
| 10 | `INVALID_NODE` |
| 11 | `TERMINAL` |
| 12 | `EMPTY_NODE` |
| 13 | `VISIT_SUM_MISMATCH` |
| 14 | `TABLE_RANGE` |
| 15 | `DEPTH_OVERFLOW` |
| 16 | `PATH_OVERFLOW` |

## 12. Module layout (new files only)

```
src/gpu/descent-errors.ts   GpuDescentError and its codes
src/gpu/arena.ts            GpuTreeArena: CPU byte mirror, index maps, GPU buffers, dirty-range writes, growth (§3, §6)
src/gpu/descend.wgsl.ts     DESCEND_WGSL, bindings, structs, status codes (§5.2, §11)
src/gpu/descend.ts          GpuDescender: pipeline creation (synchronous, M2 §2), one round, readback, decoding
src/gpu/gpu-batched.ts      GpuBatchedMcts (§5.3, §7, §10)
test/helpers/descent-reference.ts   CPU reference gather and per-step classifier, built on test/helpers/equivalence.ts (unchanged)
test/helpers/descent-workloads.ts   roots of the Step 0 harness (start, middlegame, seeded-midgame, mate-in-one-black, mate-in-one-white, fifty-move-one-ply)
test/gpu-cpu/arena.test.ts, descend-wgsl.test.ts, descent-equivalence.test.ts, gpu-batched-host.test.ts
test/gpu/g12-descent-b1.gpu-test.ts … g16-search-equivalence.gpu-test.ts
```

## 13. Tests

### 13.1 CPU suite (`npm test`)

| ID | Content |
|---|---|
| ARENA-1 | After every batch of full CPU searches (F1–F6 and descent-workload roots, B ∈ {1, 16, 64}, budgets up to 800), the arena mirror decodes (with the M2 independent `DataView` decoder) to the CPU tree. It also equals `serializeTree` of the same tree after mapping node order |
| ARENA-2 | Every §3.5 rejection with its code, raised before any write. Growth preserves the mirror bytes |
| ARENA-3 | Dirty-range coalescing: the written ranges cover exactly the changed bytes |
| DSC-1 | Static WGSL checks against `layout.ts`, the §11 bindings and the status codes. `better()` and the k = 0 expressions are textually equal to `SELECT_WGSL` |
| DSC-2 | Struct sizes: `WalkRecord` 16, `DescentStatus` 16, `params` 32 |
| EQ-2 | τ′ evaluated by hand. τ′ = τ when k = 0. The classifier handles the virtual-loss cases: N = 0 with k ≥ 1, ties with equal and unequal k |
| REF-1 | The reference gather reproduces `BatchedMcts` exactly (evaluator call lists, `BatchTrace`s, `describe()`) over the G16 grid on the CPU |
| HOST-2 | With a mock device: sync-point order S1–S4, round truncation and `vl` rewrite, poisoning on every §7.3 failure, no write after a capacity failure, reentrancy, dispose |
| EXP-1 | Unchanged, and it still passes with the new files |

### 13.2 GPU suite (`npm run test:gpu`; per adapter; no skips; G1–G11 unchanged)

Every G-test requires exact integer outputs, zero `FAIL`, and structural validity of every record.

| ID | Purpose | Pass rule |
|---|---|---|
| G12 | Descent without virtual loss: B = 1 rounds over real trees (G5-style trees, 3 option sets) and hand trees | Every step's (`localIndex`, `moveKey`, n′) is bit-identical to M2 `GpuSelector` on `serializeTree` of the same tree, mapped through the node order. Every path equals the reference gather; all steps EXACT, or NEAR_TIE in A with a reason |
| G13 | Virtual loss and collisions: hand trees built so that walks diverge only because of virtual loss; real trees with B ∈ {2, 16, 64}; N = 0, k ≥ 1 edges | Per walk, the path equals the reference under §8.3. The collision stop occurs at the same walk index as the CPU. `vl` after the round equals the CPU virtual map. Every ρ ≤ 1 |
| G14 | Terminal handling and restart: `mate-in-one-black` and `mate-in-one-white` (terminal-child revisits), `fifty-move-one-ply` (new terminal leaves) and hand trees with terminals at walk positions 0, mid and last | Terminal commits occur in the same order and at the same walk indices as `BatchedMcts`. Records after a new terminal leaf are discarded, and `vl` is rewritten. Rounds ≤ 1 + terminal events. `BatchTrace` is equal |
| G15 | Mirror consistency over full searches (all G16 searches with 800 nodes) | After S1, S3 and S4: GPU `nodes`/`edges` bytes equal the mirror; every `vl` slot is 0 at S1; tree and table buffers are byte-identical before and after each dispatch; growth starting from a small initial capacity also passes |
| G16 | Search equivalence with `BatchedMcts` | See §13.4 |

### 13.3 Mutants

Each mutant is a string substitution in test code only, passed through `{ kernelSource }`. Each must produce at least one FAIL in its target test.

| Mutant | Change | Target |
|---|---|---|
| D1 | Virtual loss ignored in the score | G13 |
| D2 | n′ excludes virtual loss | G13 |
| D3 | Unvisited test on N instead of N′ | G13 |
| D4 | Virtual loss added to the leaf edge only | G13 |
| D5 | Collision check removed | G13 / G14 |
| D6 | Descent continues past a terminal child | G14 |
| D7 | Child index off by one | G12 |
| D8 | Virtual loss decremented instead of incremented | G13 |

### 13.4 G16 acceptance: equivalence with `BatchedMcts`

**Grid:**
- **Roots** (6): `start`, `middlegame`, `seeded-midgame`, `mate-in-one-black`, `mate-in-one-white`, `fifty-move-one-ply`.
- **B ∈ {1, 16, 64}**; nodes ∈ {100, 800}; PUCT ∈ {`pmcts-v4`, `c1`}.
- That is 72 searches per adapter, each with the deterministic synthetic hash evaluator. The Lc0 evaluator is out of Phase A.

**Each search passes only if:**
1. It is **STRICT** (§8.3), with zero `FAIL`. Under the recommended policy (§16, decision 1), an admissible-divergent search fails G16.
2. `describe()`, the evaluator call list (history keys per call), the sequence of `BatchTrace`s and `simulations` are identical to `BatchedMcts` with the same options.
3. The Stage 2 invariant checker (`src/mcts/invariants.ts`) passes on the GPU search's CPU tree.
4. For B = 1, `describe()` also equals `SerialMcts`.
5. G15 holds for it (800-node searches).
6. Three repetitions on the same adapter are bit-identical, including all round records.

**Across adapters:**
- At least one hardware adapter is `PASSED`, and the RTX 5060 and the Intel iGPU are both attempted where available.
- No attempted adapter is `FAILED` or `CRASHED`.
- An adapter that could not be tested is recorded as untested.

## 14. Acceptance criteria (Phase A)

1. **R-1:** §2.2 holds. `npm run check` passes. G1–G11 pass unchanged on the same adapters.
2. **R-2:** The CPU suite passes: ARENA-1–3, DSC-1–2, EQ-2, REF-1, HOST-2 and EXP-1.
3. **R-3:** G12–G16 pass as defined in §13, and every mutant D1–D8 fails its target.
4. **R-4:** Reports record the Git SHA, the ancestry of `b433cb1`, the adapters, Node and dawn.node versions, and per-test classification counts.
5. **R-5:** No document or report claims a speedup, GPU expansion, GPU backup, GPU chess rules or GPU inference (§1.2).

## 15. Implementation sequence (after approval)

| Step | Content | Gate |
|---|---|---|
| D0 | This spec and the findings document approved | Your approval |
| D1 | `descent-errors.ts`, `arena.ts` (CPU mirror only), ARENA-1–3 | CPU suite green |
| D2 | `descend.wgsl.ts`, DSC-1–2, EQ-2; compile-only check on both adapters | Zero compiler messages |
| D3 | `descend.ts` and the arena's GPU buffers; HOST-2 (mock); G12 | G12 green; D7 fails |
| D4 | Virtual loss and collisions in the kernel path; `descent-reference.ts`, REF-1; G13 | G13 green; D1–D5 and D8 fail |
| D5 | `gpu-batched.ts` (round loop, terminal restart, commits, sync points, failures); G14, G15 | G14 and G15 green; D6 fails |
| D6 | G16 on both adapters, 3 repetitions; result section added to this document | §14 satisfied; stop for review |

## 16. Decisions requiring approval

1. **Near-tie divergence in G16.** Recommended: G16 requires STRICT searches. Any admissible-divergent search fails G16 until a written amendment reclassifies that exact case. G12–G13 accept admissible `NEAR_TIE` steps on random trees. M2 recorded 0 `NEAR_TIE` in 279,620 selections, so this is expected to be satisfiable.
2. **No edit to `src/mcts/batched.ts`.** Recommended: `GpuBatchedMcts` reimplements `runBatch`'s control flow in `src/gpu/`, reusing the exported helpers, and G16 and REF-1 enforce identity. The alternative is adding a gather hook to `BatchedMcts`, which would modify the unmerged teammate branch.
3. **Branch and commits.** Recommended: a new local branch `feat/milestone3-gpu-descent` from `b7104e9`. The first local commit holds this spec, the findings document and the `.gitignore` entry `artifacts/`. After that, one local commit per step D1–D6. Nothing is pushed or merged.

## 17. Revision 1: numerical ambiguity resolution

**Why.** The first validation (`docs/MILESTONE3_PHASE_A_REPORT.md`, §11) failed G14 and G16, though no step was ever outside the admissible set.
- **Cause.** At some steps, two edges' f64 scores were exactly equal, or one ulp apart (|gap| ≤ 1.1 × 10⁻¹⁶). Stage 1 broke the tie by prior, and the f32 kernel ordered the two scores the other way.
- **Requirement kept.** Exact behavioural equivalence with `BatchedMcts` remains required. Revision 1 makes the kernel detect every step at which its pick might differ from the f64 oracle, and hands that one selection to the CPU, which decides it with `BatchedMcts`'s exact semantics.

### 17.1 What changes and what does not

| | Before Revision 1 | Revision 1 |
|---|---|---|
| Kernel | Always takes its f32 argmax | Takes its f32 argmax only when the step is **unambiguous** (§17.2). Otherwise it stops the round with status `AMBIGUOUS` |
| Ambiguous step | Not detected | Selected by the CPU: Stage 1 `selectPuctAction` on the CPU's f64 statistics, adjusted by the CPU virtual-loss map, with Stage 1's tie-break (§17.4) |
| Resumption | — | The next round resumes **the same walk** from a host-supplied forced prefix (§17.3) |
| §8.3 STRICT, G16 | Required | Required, unchanged |
| τ′ (§8.2), admissible set, classification | — | Unchanged; τ′ is now also the basis of the GPU criterion |

### 17.2 The ambiguity criterion (kernel)

At a step of a non-forced walk at node X, the kernel selects g as before (f32 scores, strict order of M2 §5). With the same scores s₃₂ for every edge, it then decides whether g is certainly the f64 oracle's pick.

**Notation.**
- For an edge with f32 inputs (P₃₂, W₃₂, N, k), the kernel's q₃₂, u₃₂ and s₃₂ are as in §4, and N′ = N + k.
- T̂ is evaluated in f32, in this order:

  T̂ = ((|q₃₂| + u₃₂) + [k ≥ 1]·(|W₃₂| / f32(N′))) · 2⁻²⁰ + (2⁻¹¹⁸ + (C₃₂·(S₃₂ + 2)) · 2⁻¹²³)

  The W term is computed only when k ≥ 1. C₃₂ and S₃₂ are read at n′.

**Rule.** The step is **ambiguous** exactly when one of these holds:
1. **n′ = 0** and the node's flags (`SUBNORMAL_PRIOR`, `PRIOR_F32_COLLISION`, M2 §3.1) are not both 0.
2. **n′ ≥ 1** and some edge j ≠ g that is not *safely tied* with g satisfies fl(s₃₂,g − s₃₂,j) ≤ fl(T̂_g + T̂_j).

Edge j is **safely tied** with g when N_j = N_g = 0, k_j = k_g = 0, P₃₂,j = P₃₂,g, and the node's flags are 0. Every edge of X is tested, not only the runner-up.

**Guarantee (Lemma A).** Under M2 assumptions A1–A7, the §3.6 bounds and the §3.5 virtual-loss bounds: if a non-forced step is not ambiguous, then g equals Stage 1 `selectPuctAction`'s index on the CPU's virtual-loss-adjusted f64 statistics.

**Proof.**
- **(i) n′ = 0.** Every N′ is 0, so every q₆₄ = v and every u₆₄ = 0 exactly (√0 = 0). The f32 scores are all fround(v) exactly, so the f64 scores are all equal and the f32 scores are all equal. Stage 1 then picks the larger f64 prior, then the smaller MoveId. The kernel picks the larger f32 prior, then the smaller key (M2 §3.4: key order = MoveId order). With the flags 0, fround is strictly order-preserving on this node's priors (no two different f64 priors share an f32 value) and no prior flushes. So both orders agree.
- **(ii) Safely tied j.**
  - N = 0 forces W = 0 (Stage 0 edge invariants), so g and j have identical f64 inputs: equal P₆₄, because flags = 0 and P₃₂ are equal; W = 0; N = 0; k = 0.
  - Hence s₆₄,g = s₆₄,j and P₆₄,g = P₆₄,j, and Stage 1 decides between them by MoveId.
  - Their f32 inputs are also identical, so s₃₂ and P₃₂ are equal (A6), and the kernel decides by key, which is the same order.
  - Since the kernel chose g, g precedes j in both orders.
- **(iii) Other j, n′ ≥ 1.**
  - By §8.2, |s₃₂,x − s₆₄,x| ≤ τ′_x for every edge x.
  - **Claim:** T̂_x ≥ 1.43 τ′_x.
    - Write X = |q₃₂| + u₃₂ + [k ≥ 1]·|W₃₂|/N′.
    - From the component bounds of §8.2 and M2 §6.2: |q₆₄| ≤ (|q₃₂| + 1.01u|W|/N′ + 3.02η)/(1 − 6.05u); u₆₄ ≤ (u₃₂ + A_u)/(1 − 10.08u); and |W| ≤ (1 + u)|W₃₂| + 2⁻¹²⁶.
    - Hence τ′_x ≤ 11.11u·X + (6 + 1.04·C₃₂(S₃₂ + 2))·η. The largest relative coefficient of τ′ is 11.1u; the cross terms are of order u² or η.
    - The f32 evaluation of T̂ uses one division (≤ 5u, A2), two additions and one addition in the constant part (≤ u each, A1), and products with powers of two, which are exact unless they underflow. So T̂ ≥ (1 − 8u)·2⁻²⁰·X + (1 − 3u)(2⁻¹¹⁸ + 2⁻¹²³·C₃₂(S₃₂ + 2)). A flushed product is covered by the 2⁻¹¹⁸ term, since it implies a true value below 2⁻¹²⁶.
    - 2⁻²⁰(1 − 8u) = 15.99u ≥ 1.43 × 11.11u; 2⁻¹¹⁸ = 256η ≥ 1.43 × 6η; 2⁻¹²³ = 8η ≥ 1.43 × 1.04η. ∎ (Claim)
  - Suppose the oracle could prefer j, which requires s₆₄,j ≥ s₆₄,g.
    - Then D = s₃₂,g − s₃₂,j ≥ 0 satisfies D ≤ τ′_g + τ′_j ≤ (T̂_g + T̂_j)/1.43.
    - Correctly rounded subtraction gives fl(D) ≤ D(1 + u) + η, and fl(T̂_g + T̂_j) ≥ (T̂_g + T̂_j)(1 − u).
    - Since (1 + u)/1.43 < 1 − u and T̂ ≥ 256η, it follows that fl(D) ≤ fl(T̂_g + T̂_j). So j would have made the step ambiguous.
  - Hence, when no j does, s₆₄,g > s₆₄,j strictly for every non-safely-tied j. The oracle's pick is then g, without needing its tie-break. ∎ (Lemma A)

**Validation.**
- EQ-3 (§17.8) checks the Claim T̂ ≥ 1.43 τ′ on every diagnosed edge of G12, G13 and G17, with T̂ recomputed in emulated f32 from the GPU's own q₃₂ and u₃₂.
- The round checker (§17.7) asserts Lemma A on hardware for every taken, non-forced step.
- These constants change only through a revised written derivation, never by fitting to data.

**Not claimed.** The criterion is conservative: some ambiguous steps would have been resolved the same way by the GPU. Their number is reported, not minimised.

### 17.3 Forced prefix and resumption (kernel and host)

**New parameter and buffer use.**
- `DescendParams` grows to 48 bytes: the eight words of §3.3, then `prefixLength` (u32) and three pad words.
- Before a round, the host may write a forced prefix of `prefixLength` edge slots into `paths[0 .. prefixLength)`. `paths` gains `COPY_DST` usage.

**Kernel.**
- While `cursor < prefixLength`, the step takes `paths[cursor]` instead of selecting, and performs no ambiguity test. It still computes n′ and checks the visit sum and the table range, and it checks that the forced slot lies in the current node's edge range (`INVALID_NODE` otherwise).
- After the forced slot, the walk ends or continues exactly as at a selected step (§5.2), with the same collision, terminal-child, LEAF, virtual-loss and FULL rules.
- Only walk 0 of a round can be forced.

**`AMBIGUOUS` status.**
- New status `AMBIGUOUS` = 3, with `failNode` = the start position of the walk in progress and `failDetail` = the number of steps it had already taken.
- Those steps' slots are in `paths[failNode .. failNode + failDetail)`.
- The walk is not recorded, and its virtual losses are not added. Earlier records of the round are valid as usual.

### 17.4 Host resolution (§5.3 extended)

The round's records are processed exactly as in §5.3. Then, if the status is `AMBIGUOUS`:
1. If a record of the round was discarded (a new terminal leaf truncated the round), the ambiguity is **ignored**: the partial walk was computed from a state that no longer exists. The next round starts without a forced prefix.
2. **Otherwise the host resolves the ambiguity:**
   1. It validates the partial path structurally (§7.2: each step's child is expanded) and finds the node X at its end.
   2. It computes `selectPuctAction` on X's edges, each adjusted by `applyVirtualLoss(edge.stats, k)` for the CPU map's k (k = 0: the stats themselves). This is exactly `BatchedMcts.#walk`'s call, on the authoritative f64 statistics and with Stage 1's tie-break.
   3. The forced prefix of the next round is the partial path plus the chosen edge's slot.
3. **Progress guard.** An `AMBIGUOUS` status whose `failDetail` is shorter than the forced prefix of that round is a kernel error (`kernel-status`; the search is poisoned).

**Termination.**
- Each resolution makes the forced prefix one step longer than the previous ambiguous position of the same walk, and a walk has at most (tree depth + 1) steps.
- Each round produces at least one record, a terminal event, a collision, or a longer forced prefix.
- So a batch needs at most 1 + (terminal events) + (ambiguity resolutions) rounds, and the number of resolutions in one batch is at most B × (depth + 1).

**State preserved.**
- **No commit at resolution.** Pending walks and their reservations (the CPU map and the GPU vl, which §5.3's sync keeps equal), terminal commits, the collision flag and the simulation count are unchanged, so nothing can be committed twice.
- **No stale state.** The prefix exists only between consecutive rounds of one batch. It is cleared by truncation, at batch end, and on any failure.

### 17.5 Responsibilities (supersedes §1.2 and §7.1 for selection)

**GPU:**
- virtual-loss-adjusted PUCT selection at every unambiguous step;
- the ambiguity test;
- following forced prefixes;
- collision and terminal-child detection;
- virtual-loss updates of LEAF walks.

**CPU:**
- selection at every ambiguous step, on authoritative f64 statistics;
- everything listed in §1.2 as CPU work, unchanged: chess rules, evaluation, expansion, backup and reporting.

No step's selection is decided from rounded GPU statistics alone, except where Lemma A proves the result equals the oracle's.

### 17.6 Counters (reported, not used for performance claims)

`GpuBatchedMcts.protocolCounts` adds:
- `ambiguityResolutions`;
- `ambiguityIgnoredAfterTruncation`;
- `forcedPrefixRounds`, the extra dispatches caused by resolutions;
- `maxResolutionsPerWalk`;
- `resolutionsAfterRestart`, resolutions in a round dispatched after a terminal truncation in the same batch.

### 17.7 Round checker (tests)

The round checker additionally:
- accepts the forced prefix and the `AMBIGUOUS` status;
- requires every taken, non-forced step to equal the oracle (Lemma A);
- requires every forced step to equal the oracle, since the host's choice is the oracle's.

A step outside the admissible set remains a FAIL as before.

### 17.8 Tests added by Revision 1

| ID | Content |
|---|---|
| EQ-3 (CPU) | T̂ ≥ 1.43 τ′ on hand-built and emulated cases: k = 0 and k ≥ 1, unvisited, large C, tiny values. Lemma A's special cases: n′ = 0 with and without flags; safe ties |
| DSC-3 (CPU) | `DescendParams` is 48 bytes; status 3 is emitted; the forced-prefix and ambiguity text is present; mutants A1–A4 apply exactly once |
| REF-2 (CPU) | The production host loop with reference rounds that declare `AMBIGUOUS` at pseudo-random non-forced steps equals `BatchedMcts` over the whole G16 grid. This exercises resolution after virtual loss, after a terminal restart, and several times within one walk. Required: ≥ 1 resolution of each kind, and a walk with ≥ 2 resolutions |
| HOST-3 (CPU) | On the kernel model: the progress guard poisons on a non-advancing `AMBIGUOUS`; truncation clears the prefix; nothing is committed at resolution; prefixes are written before dispatch |
| G17 (GPU) | Targeted ambiguity workloads on real hardware: (a) exact ties: a zero-value evaluator on all six roots, so every W = 0; (b) near-ties: the G16 configurations that failed before Revision 1; (c) unambiguous selections: a dominant-edge root and fresh roots with flags 0 must report no `AMBIGUOUS` at the first walk; (d) ambiguity after virtual loss, (e) after a terminal restart, (f) ≥ 2 resolutions within one walk. Each search must equal `BatchedMcts` (describe, calls, traces, simulations), be STRICT with zero FAIL, and need at most 1 + terminal events + resolutions rounds per batch |
| Mutants | A1: ambiguity test disabled → G17/G16 divergence (FAIL of STRICT/equivalence). A2: forced prefix ignored → progress guard or divergence. A3: test inverted (flags unambiguous steps only) → G17(c) fails. A4: T̂ = 0 → divergence on the near-tie workload. Each must fail its target on both adapters |

G12–G16 keep every earlier requirement. G16's grid, criteria and repetitions are unchanged.

### 17.9 Files

The Revision 1 code changes `src/gpu/descend.wgsl.ts`, `src/gpu/descend.ts`, `src/gpu/gpu-batched.ts` and their tests and helpers. No Milestone 2 file and no file outside `src/gpu` and `test/` changes.
