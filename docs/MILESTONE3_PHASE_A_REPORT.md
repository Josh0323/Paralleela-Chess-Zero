# Milestone 3 Phase A: Implementation and Validation Report

**Status: Phase A GPU acceptance criteria MET after Revision 1** (`docs/MILESTONE3_GPU_DESCENT_SPEC.md` §17). G1–G17 pass on both hardware adapters, and the Phase A CPU tests pass.

**`npm run check` still FAILS** because of 2 pre-existing tests in `test/gpu-cpu/select-wgsl.test.ts`. They fail only on the CRLF checkout of the Milestone 2 spec they read, are verified identical at the `b7104e9` baseline, and pass on an LF export (§8). Those tests and their assertions are unchanged.

Official run: `npm run test:gpu`, 2026-11-28 (`node_modules/.cache/pcz-gpu/2026-11-28T02-43-12-353Z/report.json`, SHA-256 `03b32627…`, preserved in `artifacts/m3-phaseA-rev1/`).
- **RTX 5060:** PASSED, 134/134 tests.
- **Intel iGPU:** PASSED, 134/134 tests.
- **Runner verdict:** PASS. Each adapter was tested on D3D12; the Microsoft Basic Render Driver was rejected as a software renderer.
- **G16:** 72/72 searches are identical to `BatchedMcts` on each adapter. G16's round digests are identical across the two adapters for all 72 searches.
- **Not met:** `npm run check` still fails, because of the 2 CRLF failures in `test/gpu-cpu/select-wgsl.test.ts`. They predate Phase A and are verified against the baseline in §8.

This is GPU-resident **descent**, not GPU MCTS (§5). No performance claim is made. The resolution counts in §4 are frequencies, not measurements of overhead.

The pre-Revision 1 validation, in which G14 and G16 failed, is kept unchanged in §11 as history, with one correction marked there.

## 1. Commits

Local branch `feat/milestone3-gpu-descent`. Nothing was pushed, merged, rebased or amended.

| Commit | Content |
|---|---|
| `07ca021` … `cd8ce2a` | D0–D6 (§11.1) |
| `e4d011f` | Spec Revision 1: ambiguity criterion with proof, forced-prefix resumption, new tests and mutants (§17) |
| `846e3c9` | Revision 1 implementation (files below) |
| `6502824` | G12 resolves `AMBIGUOUS` stops with the oracle, as the host does, and compares only GPU-taken steps with `GpuSelector` |
| this commit | This report |

**Files changed by Revision 1:**
- **Source:** `src/gpu/descend.wgsl.ts` (shared `scoreEdge`, `ambiguityBound`, ambiguity pass, forced prefix, status `AMBIGUOUS` = 3, 48-byte params), `src/gpu/descend.ts` (prefix written into `paths`, which gains `COPY_DST`) and `src/gpu/gpu-batched.ts` (`#resolve`, the progress guard and the new counters).
- **Test helpers:** `test/helpers/descend-model.ts`, `descent-reference.ts` (forced and injected reference rounds; the checker enforces Lemma A and the T̂ margin; the f32 step emulator) and `descent-mutants.ts` (A1–A4).
- **Tests:** `test/gpu-cpu/{descend-wgsl,descend-host,descent-equivalence,gpu-batched-host}.test.ts`, `test/gpu/descent-harness.ts`, `test/gpu/g12-descent-b1.gpu-test.ts`, and the new `test/gpu/g17-ambiguity.gpu-test.ts`.

**Unchanged and verified** with `git diff --exit-code b7104e9`:
- `src/chess`, `src/search`, `src/mcts`, `src/engine`, `src/index.ts` and `app/`.
- All nine Milestone 2 `src/gpu` files, the Milestone 2 spec and `docs/benchmarks/**`.
- `scripts/run-gpu-tests.mjs`, `vitest.gpu.config.ts`, `package.json` and `package-lock.json`.
- Every test file that existed at `b7104e9`.

`b433cb1` is an ancestor of HEAD. The Step 0 artifacts and the pre-revision artifacts still match their `SHA256SUMS`.

## 2. Review of the pre-Revision 1 divergences

The review was made from the preserved records of the 2026-11-28T00-29 run.

| Adapter | Test | Searches | Failing | Failing without a divergent step | FAIL steps | Divergent accepted steps | Largest f64 gap |
|---|---|---|---|---|---|---|---|
| RTX 5060 | G16 | 72 | 17 | 0 | 0 | 102 | 2.8 × 10⁻¹⁷ |
| RTX 5060 | G14 | 36 | 12 | 0 | 0 | 96 | 1.4 × 10⁻¹⁷ |
| Intel iGPU | G16 | 72 | 21 | 0 | 0 | 87 | 2.8 × 10⁻¹⁷ |
| Intel iGPU | G14 | 36 | 16 | 0 | 0 | 82 | 1.1 × 10⁻¹⁶ |

G14 "failing" counts searches that were non-STRICT or not equal after every batch.

**Every mismatch is explained by numerical ambiguity, and there was no other cause:**
- Every failing search had at least one accepted step where the GPU took an admissible edge other than the f64 oracle's.
- No search with zero such steps failed.
- No step was ever outside the admissible set.
- Of the recorded first divergences, 15 of 17 (RTX G16) and 15 of 21 (Intel G16) had an f64 gap of exactly 0. The rest were one f64 ulp.

**Representative comparison** (corrected; reconstructed from the evidence).
- **Hardware record.** On both adapters, the first divergence of `fifty-move-one-ply|B1|N100|pmcts-v4` was "oracle 3, gpu 5, gap 0" (G14/G16 records, run 2026-11-28T00-29). The tree first differed after batch 29.
- **CPU reconstruction.** The search is deterministic, so a CPU replay of `BatchedMcts` (`artifacts/m3-phaseA-rev1/tie-evidence2.mjs` and its output; run with `node <script> <worktree>` after `npm run build`; no hardware rerun) recovers the state just before that step, after 29 simulations, n = 29:
  - root edge 3 is **a1a5**: P = 8/87, N = 3, W = 0;
  - root edge 5 is **a1a7**: P = 6/87, N = 2, W = 0.
- **The tie.** Every child is a draw, so q = 0 for both. P/(1 + N) is 8/87/4 = 6/87/3 = 2/87, so the two scores are equal in real arithmetic, and the f64 scores are bit-identical (0.1549349547002803).
- **Stage 1's pick.** It breaks the exact tie by the larger prior and picks **a1a5**.
- **The GPU's pick.** The kernel picked **a1a7** on both adapters. A correctly rounded f32 emulation of the kernel's expression also ties exactly, at 0.15493494, and would pick a1a5 by its f32 prior. So the hardware's f32 arithmetic must have made a1a7's score strictly larger. That is within WGSL's 2.5-ULP division allowance and its FMA freedom (M2 A2, A4).
- **What is not known.** G14 and G16 did not record diagnostics, so the hardware's f32 values themselves are not available.
- **Correction.** An earlier version of this paragraph named a1a6 (3/87, N = 2) and a1f1 (5/87, N = 4) and said Stage 1 picked a1a6 "by its larger prior". That was wrong on two counts: a1a6 has the smaller prior, and that pair came from the JavaScript kernel model during debugging, where the f64 gap was 2.8 × 10⁻¹⁷ (not 0) and the divergence occurred at simulation 77, not on hardware.

**Correction to the earlier report.** It said no divergent step occurred in a discarded walk in G16. In fact 4 did on each adapter, one in each of the four `mate-in-one-white|B16` searches. So the G16 totals of 106 (RTX) and 91 (Intel) divergent steps are 102 + 4 and 87 + 4. Section 11 is annotated accordingly.

## 3. Revision 1 in brief

**Ambiguity test (spec §17.2).** At each non-forced step, the kernel tests **every** edge j ≠ g against its f32 pick g. The step is ambiguous when fl(s_g − s_j) ≤ fl(T̂_g + T̂_j), where:
- T̂ = ((|q| + u) + [k ≥ 1]·|W|/N′)·2⁻²⁰ + (2⁻¹¹⁸ + C(S + 2)·2⁻¹²³), evaluated in f32;
- T̂ covers the virtual-loss-adjusted inputs through k, N′ and the |W|/N′ term of τ′.

There are two exact special cases:
- **n′ = 0:** the step is ambiguous only when the node's prior flags are set.
- **Safely tied unvisited edges:** edges with identical f64 inputs are excluded, since the oracle and the kernel break their tie the same way.

**Lemma A** (spec §17.2, with proof): an unflagged pick equals Stage 1's pick on the CPU's f64 virtual-loss-adjusted statistics. It rests on T̂ ≥ 1.43·τ′ and the error bound τ′ of §8.2.

**Resolution (spec §17.4).**
- On `AMBIGUOUS`, the host calls `selectPuctAction` on the authoritative f64 statistics, adjusted by the CPU virtual-loss map, with Stage 1's tie-break. This is `BatchedMcts.#walk`'s exact call.
- The next round resumes **the same walk** from a forced prefix: the partial path plus the CPU's choice.
- Nothing is committed at a resolution. Reservations, pending leaves, terminal commits, the collision flag and the simulation count are unchanged.
- The ambiguity is ignored if a truncation in the same round made the partial walk stale.
- A progress guard poisons the search if the kernel stops inside a forced prefix.
- Rounds per batch are at most 1 + terminal events + resolutions; G13–G17 assert this per batch.

## 4. Acceptance results (official run, both adapters)

All rows pass on both adapters. Where the two adapters' counts differ, both are given.

| Test | Result |
|---|---|
| PF-1–PF-6, host smoke, lifetime, G1–G11 | **Pass**, unchanged. G5: 26,625 selections, all EXACT. G11 maximum ρ: RTX 0.165 / 0.233 / 0.277, Intel 0.186 / 0.233 / 0.212. Cross-adapter: 99/99 workloads with identical results |
| G12 | **Pass** (2/2). 144 walks, 299 walk steps. 291 GPU selections are bit-identical to Milestone 2 `GpuSelector`, and 8 were CPU resolutions. 0 FAIL. Maximum ρ ≤ 0.30. Mutant D7: 16 failing cases |
| G13 | **Pass** (7/7). 246 rounds, 4,293 steps, all EXACT, 0 FAIL, **0 unflagged divergence**. 75 rounds stopped `AMBIGUOUS`; stops were 123 FULL, 12 COLLISION, 36 TERMINAL_CHILD. 102 rounds started mid-batch. The vl buffer equalled the CPU map after every round. Maximum ρ 0.41 |
| G14 | **Pass** (5/5). 36 searches, all STRICT and equal to `BatchedMcts` after **every** batch (previously 12 and 16 failed). 0 FAIL in 24,289 steps. Hand-placed new terminals at the first, a middle and the last walk all pass. Mutant D6: 18/18 |
| G15 | **Pass** (2/2). 36 searches, 19,975 rounds, 0 inconsistencies at the sync points; growth from 2 nodes in 8 searches |
| G16 | **Pass**: 72/72 searches. STRICT; describe, calls, traces and simulations equal to `BatchedMcts`; deterministic over 3 repetitions; B = 1 equals `SerialMcts` (24/24); round bound held. 71,323 steps per run: 70,762 EXACT, 561 NEAR_TIE where the GPU took the oracle's edge, **0 NEAR_TIE where it took another edge, 0 FAIL**. Round digests identical across adapters |
| G17 | **Pass** (5/5). 45 searches: 24 zero-value exact-tie searches on all six roots and all 21 previously divergent G16 configurations. All are STRICT and equal to `BatchedMcts`. The unambiguous cases (fresh roots at n′ = 0 and a clear winner) produced no `AMBIGUOUS` |

### 4.1 Ambiguity resolution (counts per adapter; identical on both)

| Workload | Checked steps | Rounds | CPU resolutions | Extra dispatches (forced-prefix rounds) | Ignored after truncation | Resolutions after a terminal restart | Most per walk |
|---|---|---|---|---|---|---|---|
| G16 (72 searches) | 71,323 | 22,633 | 1,141 (1.60 % of checked steps) | 1,141 (5.04 % of rounds) | 152 | 240 | 1 |
| G17 (45 searches) | 36,932 | 16,613 | 4,344 (11.8 %) | 4,344 (26.1 %) | 201 | 305 | 3 |
| G12 | 299 walk steps | 152 | 8 | 8 | — | — | — |

**Coverage of the requested cases.**
- **Ambiguity with virtual loss present:** 3,233 occurrences in G17.
- **Several resolutions in one walk:** up to 3 in G17 on hardware, and up to 6 in REF-2.
- **CPU-only exercise (REF-2):** 23,504 injected resolutions over the whole G16 grid. All 72 searches equal `BatchedMcts`, with zero commit violations.

"Checked steps" counts each step every time the round checker validates it, so forced steps are counted again. These frequencies describe this workload only. **They are not a measurement of overhead, and no performance conclusion is drawn from them.**

### 4.2 Shader mutation tests (failing cases, RTX / Intel)

| Mutant | Target | Failing cases |
|---|---|---|
| D1 virtual loss ignored | G13 | 196 / 196 of 246 |
| D2 n′ excludes virtual loss | G13 | 190 / 190 |
| D3 unvisited test on N | G13 | 105 / 105 |
| D4 virtual loss on the leaf only | G13 | 149 / 149 |
| D5 no collision check | G13 | 12 / 12 (every collision case) |
| D6 past a terminal child | G14 | 18 / 18 |
| D7 child off by one | G12 | 16 / 16 |
| D8 virtual loss decremented | G13 | 191 / 191 |
| **A1** ambiguity never reported | G17 | 30 / 30 of 39 |
| **A2** forced prefix ignored | G17 | 26 / 30 of 39 |
| **A3** ambiguity test inverted | G17 (c) | 4 / 4 unambiguous cases flagged |
| **A4** T̂ = 0 | G17 | 5 / 9 of 39 |

The Milestone 2 mutants M1–M6 still fail their unchanged targets.

### 4.3 Numerical bound validation

- **Proof.** Spec §17.2: the Claim T̂ ≥ 1.43·τ′ and Lemma A.
- **CPU (EQ-3).** Hand cases: the fifty-move exact tie, a near-tie, a tie created by virtual loss, a clear winner, n′ = 0 with and without the prior-collision flag, and a safe tie. A property test on 20,000 random nodes with value grids that produce many exact and near ties found every unflagged pick equal to the oracle, and T̂/τ′ ≥ 1.43 on every edge.
- **Hardware.** For every diagnosed edge of G12 and G13, T̂ is recomputed in emulated f32 from the GPU's own q₃₂ and u₃₂. The smallest T̂/τ′ was **1.44144** on both adapters, above the required 1.43. The bound is tight but holds, as designed: 2⁻²⁰/11.1u ≈ 1.441.
- **Lemma A on hardware.** The round checker failed every unflagged step that differed from the oracle. None occurred in G12–G17.

## 5. CPU/GPU responsibilities after Revision 1

**GPU:**
- virtual-loss-adjusted PUCT selection at every **unambiguous** step;
- the ambiguity test;
- following forced prefixes;
- collision and terminal-child detection;
- virtual-loss updates of LEAF walks.

**CPU:**
- **selection at every ambiguous step**, on authoritative f64 statistics with Stage 1's tie-break;
- walk validation, truncation and restart, and the virtual-loss rewrite;
- chess rules, evaluation, expansion, backup and reporting.

No selection is decided from rounded GPU statistics except where Lemma A proves it equals the oracle's.

## 6. CPU suite

`npx vitest run`: 1,050 of 1,052 pass.
- **Phase A files:** ARENA 19, descend-host 18, DSC 20, EQ-2/EQ-3 12, and GpuBatchedMcts host 195 (REF-1 72, REF-2 72, HOST-2 including STRICT on the model, HOST-3, failure handling).
- **The 2 failures** are the CRLF failures (§8).
- `tsc` passes on both the source and the test configurations.

## 7. Remaining limitations

- **No performance measurement or claim.** Each resolution costs one extra dispatch and readback.
- **Assumptions on the hardware.** Lemma A rests on Milestone 2 assumptions A1–A7: correct rounding of + and ×, division within 2.5 ULP, and deterministic re-evaluation within a dispatch. PF-2, PF-3 and G10 check these per adapter.
- **Tight margin.** The bound's margin is narrow (observed 1.4414 against 1.43). Any change to the constants needs a revised derivation (§17.2).
- **Tested scope.** Only the synthetic and zero-value evaluators were used (no live Lc0). Two adapters on one machine; no browser.
- **Unexplained slow setup.** In the pre-revision run, G12's device setup on the RTX 5060 once timed out after 120 s (§11.3). It did not recur in the official Revision 1 run.

## 8. CRLF baseline verification (non-mutating)

Evidence is in `artifacts/m3-phaseA-rev1/crlf-baseline-check.txt`.
- `git diff b7104e9` shows no change to `test/gpu-cpu/select-wgsl.test.ts` or to the Milestone 2 spec it reads.
- The checked-out spec has 1,074 CR bytes, while its blob at `b7104e9` and at HEAD has 0. With CR stripped, the working copy equals the blob.
- With `core.autocrlf=true`, which was left unchanged, exports of both `b7104e9` and HEAD fail the same 2 tests.
- With `git -c core.autocrlf=false archive` (LF), both exports pass 20/20.

The failures are therefore a checkout line-ending artifact that predates Phase A and is unchanged by it. `npm run check` fails at its test step because of them, and this report does not hide that.

## 9. Acceptance verdict

| Criterion (spec §14, §17.8) | Status |
|---|---|
| R-1: preserved files unchanged; G1–G11 pass | Met. `npm run check` fails only through the pre-existing CRLF tests (§8) |
| R-2: CPU suite (ARENA, DSC, EQ-2, EQ-3, REF-1, REF-2, HOST-2, HOST-3, EXP-1) | Met |
| R-3: G12–G17 pass; D1–D8 and A1–A4 fail their targets | Met on both adapters |
| R-4: provenance recorded | Met (§1; the run reports) |
| R-5: no claim of speedup or of GPU expansion, backup, chess rules or inference | Met |

## 10. Reproducing

```powershell
npx tsc -p tsconfig.json --noEmit; npx tsc -p tsconfig.test.json --noEmit
npx vitest run                                     # expect 1050/1052 (2 pre-existing CRLF failures)
npm run test:gpu                                   # G1–G17 on every hardware adapter
git -c core.autocrlf=false archive b7104e9 | tar -x -C <empty dir>   # LF export for the CRLF check
git diff --exit-code b7104e9 -- src/chess src/search src/mcts src/engine src/index.ts app docs/MILESTONE2_GPU_SELECTION_SPEC.md docs/benchmarks scripts/run-gpu-tests.mjs vitest.gpu.config.ts package.json package-lock.json
```

## 11. Pre-Revision 1 validation (superseded; kept as history)

The text below is the report as it stood at `cd8ce2a`. Its acceptance verdict, its G14/G16 results and its §9 options are superseded by §1–§10 above.

### 11.0 Original summary

**Status: implemented; acceptance NOT met. Stopped for a decision.** This report covers the GPU-resident batched descent of `docs/MILESTONE3_GPU_DESCENT_SPEC.md`.

**Overall result.**
- Every check of descent correctness passes: zero FAIL classifications in 300,000+ checked descent steps on two GPUs, every error ratio ≤ 0.44, every mutant caught, and the arena consistent at every sync point.
- **G16, the acceptance gate, fails.** Searches pass in 55 of 72 configurations on the RTX 5060 and 51 of 72 on the Intel iGPU.
- **G14's main test also fails**, on 4 configurations on the RTX 5060 and 8 on the Intel iGPU.
- **Cause of every failure:** at some step the f64 oracle and the f32 kernel score two edges equally, or one f64 ulp apart. This happens where the scores are exactly equal in real arithmetic. Stage 1 breaks the tie by prior, while the GPU's f32 rounding orders the two scores the other way. The GPU's pick is admissible (§8.3), but it is a different edge from `BatchedMcts`'s. Under the approved policy ("near-ties that produce a different edge from `BatchedMcts` must fail G16") that is a failure.
- This cannot be resolved within the approved specification (§9). No tolerance, assertion or criterion was relaxed.

This is GPU-resident **descent**, not GPU MCTS. Chess rules, inference, expansion and backup run on the CPU (§2). No performance claim is made; nothing in Phase A measures speed.

### 11.1 Commits and changed files

Branch `feat/milestone3-gpu-descent` (local), created from `b7104e9`, which contains `b433cb1` unchanged. Nothing was pushed, merged, rebased or amended.

| Commit | Step | Content |
|---|---|---|
| `07ca021` | D0 | Spec, Step 0 findings, `.gitignore` entry `artifacts/` |
| `3e2490a` | D1 | `src/gpu/descent-errors.ts`; `src/gpu/arena.ts` (`TreeMirror`); `test/gpu-cpu/arena.test.ts`; `test/helpers/descent-workloads.ts` |
| `3ed5d46` | D2 | `src/gpu/descend.wgsl.ts`; `test/helpers/descent-mutants.ts`; `test/helpers/descent-reference.ts` (τ′ and the step classifier); `test/gpu-cpu/descend-wgsl.test.ts`; `test/gpu-cpu/descent-equivalence.test.ts` |
| `9df3470` | D3 | `src/gpu/descend.ts` (`GpuDescender`); `GpuTreeArena` in `arena.ts`; `test/helpers/descend-model.ts` (JavaScript kernel model for the mock); `test/helpers/descent-trees.ts`; `test/gpu-cpu/descend-host.test.ts`; `test/gpu/descent-harness.ts`; `test/gpu/g12-descent-b1.gpu-test.ts` |
| `9942c46` | D4 | Reference walks and rounds plus the round checker in `descent-reference.ts`; `test/gpu/g13-virtual-loss.gpu-test.ts` |
| `1d9ccd1` | D5 | `src/gpu/gpu-batched.ts` (`GpuBatchedMcts`); the virtual-loss replay fix in `arena.ts`; `test/helpers/arena-check.ts`; `test/gpu-cpu/gpu-batched-host.test.ts`; `test/gpu/g14-terminal-restart.gpu-test.ts`; `test/gpu/g15-mirror-consistency.gpu-test.ts` |
| D6 (this commit) | D6 | `test/gpu/g16-search-equivalence.gpu-test.ts`; harness memory fix (per-batch trees made opt-in); this report |

**Unchanged and verified** with `git diff --exit-code b7104e9`:
- `src/chess`, `src/search`, `src/mcts`, `src/engine`, `src/index.ts` and `app/`.
- All nine Milestone 2 `src/gpu` files and `docs/MILESTONE2_GPU_SELECTION_SPEC.md`.
- `docs/benchmarks/**`, `scripts/run-gpu-tests.mjs`, `vitest.gpu.config.ts`, `package.json` and `package-lock.json`.
- Every test file that existed at `b7104e9`.

`git merge-base --is-ancestor b433cb1 HEAD` succeeds. The Step 0 artifacts in `artifacts/m3-step0/` still match their `SHA256SUMS`.

### 11.2 Responsibilities as implemented

| Component | Where | Code |
|---|---|---|
| Tree statistics and structure (authoritative) | CPU, as f64 `TreeEdge.stats` | `src/mcts/node.ts`, unchanged |
| Byte mirror, index maps, dirty ranges, growth | CPU | `TreeMirror` (`src/gpu/arena.ts`) |
| GPU tree, virtual-loss buffers and their writes | GPU buffers, written only by the host | `GpuTreeArena` (`src/gpu/arena.ts`) |
| Virtual-loss-adjusted PUCT, in-order walks, collision and terminal-child stops | **GPU**: one 256-thread workgroup per round | `DESCEND_WGSL` (`src/gpu/descend.wgsl.ts`), `GpuDescender` (`src/gpu/descend.ts`) |
| Structural validation of walks, truncation and restart, rewriting the virtual-loss buffer from the CPU map | CPU | `GpuBatchedMcts.runBatch` (`src/gpu/gpu-batched.ts`) |
| `play`, `status`, terminal detection of new leaves | CPU (chess.js) | `ChessState`, unchanged |
| Evaluation, expansion, backup (`#commit` copied from `BatchedMcts`) | CPU | `readEvaluations`, `expandedNode`, `terminalNode`, `backupPath`, unchanged |

The kernel binds the tree and table buffers read-only and uses no atomics. Only thread 0 writes storage, and each virtual-loss update is followed by `storageBarrier()`. `better()`, the argmax reduction, and the k = 0 score expressions are textually identical to Milestone 2's kernel (DSC-1).

### 11.3 Results on the applicable adapters

Official run: `npm run test:gpu`, 2026-11-28 (report `node_modules/.cache/pcz-gpu/2026-11-28T00-29-12-733Z/report.json`, SHA-256 `036d76fa…`, copied to `artifacts/m3-phaseA/`).
- Adapters: NVIDIA GeForce RTX 5060 Laptop GPU (D3D12, driver 32.0.16.1074, newer than Milestone 2's 32.0.15.9608) and Intel(R) Graphics (xe-lpg, 32.0.101.8860).
- Software stack: Node 24.22.3, dawn.node 0.6.2.
- Microsoft Basic Render Driver: rejected as software and never requested.
- Runner verdict: **FAIL**, because G14 and G16 fail on both adapters.

| Test | RTX 5060 | Intel iGPU | Notes |
|---|---|---|---|
| PF-1–PF-6, host smoke, lifetime | pass | pass | Unchanged Milestone 2 tests |
| G1–G11 | **pass** (all 101 tests) | **pass** | G5: 26,625 selections, all EXACT. G11 maximum ρ: RTX q 0.165, u 0.233, score 0.277; Intel q 0.186, u 0.233, score 0.212. Identical to Milestone 2 |
| G12 | **pass** (2/2; see note) | **pass** (2/2) | 299 steps per adapter: 295 EXACT, 4 NEAR_TIE where the GPU took the oracle's edge, 0 FAIL. All 299 steps are bit-identical to Milestone 2 `GpuSelector` (local index, move key, n′). Maximum ρ 0.30 |
| G13 | **pass** (7/7) | **pass** (7/7) | 246 rounds, 3,221 walks, 6,915 steps: 6,875 EXACT, 40 NEAR_TIE (36 where the GPU took the oracle's edge, 4 where it took another edge), 0 FAIL. Stops: 164 FULL, 24 COLLISION, 58 TERMINAL_CHILD. 102 rounds started from a mid-batch virtual-loss state. The vl buffer equalled the CPU map after every round. Maximum ρ: q 0.29, u 0.43, score 0.35 |
| G14 | **fail** (4/5) | **fail** (4/5) | The main test fails on 4 configurations (RTX) and 8 (Intel); §4. Passing: hand-placed new terminals at the first, a middle and the last walk of a round (each identical to `BatchedMcts` after every batch, and STRICT); mutant D6; 0 FAIL in 24,443 steps; no batch exceeded 1 + (terminal events) rounds |
| G15 | **pass** (2/2) | **pass** (2/2) | 36 searches of 800 nodes, 19,259 rounds, 0 inconsistencies at the sync points (before every round, after every round, after every batch); growth from 2 nodes in 8 searches |
| G16 | **fail**: 55/72 searches | **fail**: 51/72 searches | §4. 0 FAIL in 71,207 steps per adapter. All 72 searches deterministic over 3 repetitions. B = 1 equals `SerialMcts` in all 24 cases |

**Note on G12 (RTX 5060).** In the full run, G12's device-acquisition hook timed out after 120 s, right after the 270 s G16 file, so its 2 tests were reported as skipped. The same file passed 2/2 on that adapter before the full run and again on rerun afterwards, with results identical to the Intel iGPU's. The rerun is preserved in `artifacts/m3-phaseA/gpu-run-…-g12-rerun/`. The cause of the slow acquisition was not investigated.

**CPU suite** (`npx vitest run`): 967 of 969 pass.
- Phase A files: ARENA 19, descend-host 18, DSC 16, EQ-2 8, and GpuBatchedMcts host 120. The last includes REF-1 over the 72-search grid, HOST-2 over the 36 100-node searches on the kernel model, and the failure tests.
- The 2 failures are the CRLF checkout failures in `test/gpu-cpu/select-wgsl.test.ts`, which predate Phase A. That test reads `docs/MILESTONE2_GPU_SELECTION_SPEC.md`, which `core.autocrlf=true` checks out with CRLF; they also occur at `b7104e9`. As a consequence, `npm run check` fails at its test step.
- `tsc` passes on both the source and the test configurations, and `npm run typecheck:app` passes.

### 11.4 Search equivalence (G16)

Each search is compared with `BatchedMcts` (same options and synthetic evaluator) on: STRICT, `describe()`, evaluator calls, BatchTraces, simulations, `SerialMcts` when B = 1, determinism over 3 runs, the round bound, and zero FAIL. A failing cell lists the criteria that failed. "Divergent steps" counts accepted steps where the GPU took an admissible edge other than the oracle's. **[Corrected in §2: 4 divergent steps per adapter did occur in discarded walks, one in each mate-in-one-white B16 search.]** ~~No divergent step occurred in a discarded walk in any G16 search.~~

| Configuration | Steps | RTX 5060 | Divergent steps (RTX) | Intel iGPU | Divergent steps (Intel) |
|---|---|---|---|---|---|
| start · B1 · N100 · pmcts-v4 | 220 | PASS | 0 | PASS | 0 |
| start · B16 · N100 · pmcts-v4 | 201 | PASS | 0 | PASS | 0 |
| start · B64 · N100 · pmcts-v4 | 188 | PASS | 0 | PASS | 0 |
| start · B1 · N800 · pmcts-v4 | 2562 | PASS | 0 | PASS | 0 |
| start · B16 · N800 · pmcts-v4 | 2578 | PASS | 0 | PASS | 0 |
| start · B64 · N800 · pmcts-v4 | 2352 | FAIL (strict, describe, calls) | 1 | FAIL (strict, describe, calls) | 1 |
| start · B1 · N100 · c1 | 224 | PASS | 0 | PASS | 0 |
| start · B16 · N100 · c1 | 201 | PASS | 0 | PASS | 0 |
| start · B64 · N100 · c1 | 188 | PASS | 0 | PASS | 0 |
| start · B1 · N800 · c1 | 2812 | PASS | 0 | PASS | 0 |
| start · B16 · N800 · c1 | 2710 | PASS | 0 | PASS | 0 |
| start · B64 · N800 · c1 | 2356 | FAIL (strict, calls) | 2 | FAIL (strict, calls) | 1 |
| middlegame · B1 · N100 · pmcts-v4 | 213 | PASS | 0 | PASS | 0 |
| middlegame · B16 · N100 · pmcts-v4 | 210 | PASS | 0 | PASS | 0 |
| middlegame · B64 · N100 · pmcts-v4 | 180 | PASS | 0 | PASS | 0 |
| middlegame · B1 · N800 · pmcts-v4 | 2457 | FAIL (strict, calls) | 1 | FAIL (strict, calls) | 1 |
| middlegame · B16 · N800 · pmcts-v4 | 2409 | FAIL (strict, describe, calls) | 1 | FAIL (strict, describe, calls) | 1 |
| middlegame · B64 · N800 · pmcts-v4 | 2154 | PASS | 0 | PASS | 0 |
| middlegame · B1 · N100 · c1 | 219 | PASS | 0 | PASS | 0 |
| middlegame · B16 · N100 · c1 | 209 | PASS | 0 | PASS | 0 |
| middlegame · B64 · N100 · c1 | 180 | PASS | 0 | PASS | 0 |
| middlegame · B1 · N800 · c1 | 2528 | FAIL (strict, calls) | 1 | FAIL (strict, calls) | 1 |
| middlegame · B16 · N800 · c1 | 2457 | PASS | 0 | PASS | 0 |
| middlegame · B64 · N800 · c1 | 2173 | PASS | 0 | PASS | 0 |
| seeded-midgame · B1 · N100 · pmcts-v4 | 199 | PASS | 0 | PASS | 0 |
| seeded-midgame · B16 · N100 · pmcts-v4 | 178 | PASS | 0 | PASS | 0 |
| seeded-midgame · B64 · N100 · pmcts-v4 | 163 | PASS | 0 | PASS | 0 |
| seeded-midgame · B1 · N800 · pmcts-v4 | 2389 | PASS | 0 | PASS | 0 |
| seeded-midgame · B16 · N800 · pmcts-v4 | 2319 | PASS | 0 | PASS | 0 |
| seeded-midgame · B64 · N800 · pmcts-v4 | 2103 | PASS | 0 | PASS | 0 |
| seeded-midgame · B1 · N100 · c1 | 216 | PASS | 0 | PASS | 0 |
| seeded-midgame · B16 · N100 · c1 | 177 | PASS | 0 | PASS | 0 |
| seeded-midgame · B64 · N100 · c1 | 163 | PASS | 0 | PASS | 0 |
| seeded-midgame · B1 · N800 · c1 | 2422 | PASS | 0 | PASS | 0 |
| seeded-midgame · B16 · N800 · c1 | 2333 | PASS | 0 | PASS | 0 |
| seeded-midgame · B64 · N800 · c1 | 2121 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B1 · N100 · pmcts-v4 | 143 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B16 · N100 · pmcts-v4 | 119 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B64 · N100 · pmcts-v4 | 118 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B1 · N800 · pmcts-v4 | 843 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B16 · N800 · pmcts-v4 | 822 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B64 · N800 · pmcts-v4 | 827 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B1 · N100 · c1 | 148 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B16 · N100 · c1 | 117 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B64 · N100 · c1 | 118 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B1 · N800 · c1 | 848 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B16 · N800 · c1 | 820 | PASS | 0 | PASS | 0 |
| mate-in-one-black · B64 · N800 · c1 | 824 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B1 · N100 · pmcts-v4 | 303 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B16 · N100 · pmcts-v4 | 268 | PASS | 0 | FAIL (strict, calls, traces) | 1 |
| mate-in-one-white · B64 · N100 · pmcts-v4 | 131 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B1 · N800 · pmcts-v4 | 2383 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B16 · N800 · pmcts-v4 | 2391 | PASS | 0 | FAIL (strict, calls, traces) | 1 |
| mate-in-one-white · B64 · N800 · pmcts-v4 | 863 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B1 · N100 · c1 | 303 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B16 · N100 · c1 | 267 | PASS | 0 | FAIL (strict, describe, calls, traces) | 1 |
| mate-in-one-white · B64 · N100 · c1 | 130 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B1 · N800 · c1 | 2383 | PASS | 0 | PASS | 0 |
| mate-in-one-white · B16 · N800 · c1 | 2384 | PASS | 0 | FAIL (strict, calls, traces) | 1 |
| mate-in-one-white · B64 · N800 · c1 | 854 | PASS | 0 | PASS | 0 |
| fifty-move-one-ply · B1 · N100 · pmcts-v4 | 100 | FAIL (strict) | 8 | FAIL (strict) | 7 |
| fifty-move-one-ply · B16 · N100 · pmcts-v4 | 177 | FAIL (strict) | 8 | FAIL (strict) | 7 |
| fifty-move-one-ply · B64 · N100 · pmcts-v4 | 182 | FAIL (strict) | 8 | FAIL (strict) | 7 |
| fifty-move-one-ply · B1 · N800 · pmcts-v4 | 800 | FAIL (strict) | 8 | FAIL (strict) | 7 |
| fifty-move-one-ply · B16 · N800 · pmcts-v4 | 877 | FAIL (strict) | 8 | FAIL (strict) | 7 |
| fifty-move-one-ply · B64 · N800 · pmcts-v4 | 882 | FAIL (strict) | 8 | FAIL (strict) | 7 |
| fifty-move-one-ply · B1 · N100 · c1 | 100 | FAIL (strict) | 8 | FAIL (strict) | 6 |
| fifty-move-one-ply · B16 · N100 · c1 | 177 | FAIL (strict) | 8 | FAIL (strict) | 6 |
| fifty-move-one-ply · B64 · N100 · c1 | 182 | FAIL (strict) | 8 | FAIL (strict) | 6 |
| fifty-move-one-ply · B1 · N800 · c1 | 800 | FAIL (strict) | 8 | FAIL (strict) | 6 |
| fifty-move-one-ply · B16 · N800 · c1 | 877 | FAIL (strict) | 8 | FAIL (strict) | 6 |
| fifty-move-one-ply · B64 · N800 · c1 | 882 | FAIL (strict) | 8 | FAIL (strict) | 6 |

**What the failures have in common:**
- **Every failing search fails STRICT.** The f64 score gap at the first divergent step is 0 (an exact f64 tie) or one ulp (1.4 × 10⁻¹⁷ to 5.6 × 10⁻¹⁷). The τ′ margins there are about 10⁻⁷.
- **Example.** **[Corrected; see §2.]** On hardware, the fifty-move B = 1 divergence was a1a5 (P = 8/87, N = 3) against a1a7 (P = 6/87, N = 2), with bit-identical f64 scores. Stage 1 picked a1a5 by its larger prior, and the GPU picked a1a7. ~~The a1a6/a1f1 example previously given here came from the JavaScript model, and it misstated the tie-break.~~
- **Which failures change the result:**
  - Fifty-move searches end with identical trees and calls; only STRICT fails, because the visit order changes. At B = 1 the trees differ from batch 29 until the end.
  - Five 800-node searches on the start and middlegame roots, and four mate-in-one-white B = 16 searches on Intel only, change evaluator calls, and some change the final tree.
- **The adapters differ.** 55 of 72 round digests are identical across adapters; the 17 that differ are failing searches. The Intel iGPU also diverges on mate-in-one-white B = 16, which the RTX 5060 does not. This is consistent with WGSL's division accuracy (2.5 ULP) and FMA freedom (Milestone 2 A2, A4).
- **None of this was a FAIL.** Every divergent pick lies in the admissible set A computed with τ′.

### 11.5 Shader mutation tests

Every mutant applies exactly once (DSC-1) and fails its target on both adapters.

| Mutant | Change | Target | Failed cases (RTX / Intel) |
|---|---|---|---|
| D1 | Virtual loss ignored in the score | G13 | 204 / 204 of 246 |
| D2 | n′ excludes virtual loss | G13 | 204 / 204 of 246 |
| D3 | Unvisited test on N, not N′ | G13 | 142 / 142 of 246 |
| D4 | Virtual loss on the leaf edge only | G13 | 154 / 154 of 246 |
| D5 | Collision check removed | G13 | 24 / 24 of 246 (every collision case) |
| D6 | Descent continues past a terminal child | G14 | 18 / 18 of 18 |
| D7 | Child index off by one | G12 | 16 / 16 of 16 |
| D8 | Virtual loss decremented | G13 | 196 / 196 of 246 |

The Milestone 2 mutants M1–M6 still fail their G1–G5 targets (unchanged tests).

### 11.6 Defect found and fixed during D5

**What went wrong.** The kernel adds one virtual loss per edge of each LEAF walk in the GPU buffer, but the CPU mirror did not record those increments. After a new terminal leaf truncated a round, the host set the discarded walks' slots in the mirror to the CPU map's value (0). The mirror already held 0, so nothing was marked dirty, and the GPU kept the stale reservations. The next round then selected with wrong virtual losses.

**How it was found.** HOST-2 (the JavaScript kernel model on the mock) caught it on mate-in-one-black. REF-1 could not, because its rounds never touch GPU buffers.

**The fix** (`TreeMirror.recordGpuVirtualLoss`, `GpuBatchedMcts.#syncVirtualLoss`):
1. After each round, the host replays the kernel's increments into the mirror.
2. It then sets every touched slot to the CPU map's count, which marks every differing slot dirty.
3. The next flush writes those slots.

**Verification.**
- At every dispatch of every 800-node search, G15 checks that the vl buffer equals the CPU map. Truncations were exercised throughout (256 new-terminal truncations and 844 discarded records per adapter in G16).
- The rewrite preserves pending reservations: all accepted walks keep their virtual losses, and the truncating and discarded walks lose theirs.
- Committed terminal updates are flushed before the next round.
- Simulation accounting matches `BatchedMcts`: REF-1 and G16 compare BatchTraces and `simulations`.

### 11.7 Implementation details and interpretations needing review

None of these changes a bound, a tolerance, or an acceptance criterion. Each is stated so that it can be checked.

1. **`DescendParams` padding.** The spec's eighth word is "pad"; it carries `diagStride` (0 when diagnostics are off).
2. **Depth check.** A batch starts only if the tree depth + 2 ≤ `maxDepth`, so that `DEPTH_OVERFLOW` can never occur after a batch's first GPU write. Path capacity per round is want × (tree depth + 1), which no walk can exceed.
3. **End of batch.** After every batch, including one whose evaluator or backup failed, the host zeroes the batch's virtual losses and flushes. The GPU arena therefore equals the CPU tree with vl = 0 whenever `runBatch` returns, which is stricter than "zero at the next S1".
4. **STRICT over accepted walks.** STRICT is evaluated over the walks the host accepts. Walks discarded after a new terminal leaf have no `BatchedMcts` counterpart. Their steps must still be admissible (zero FAIL), and their divergence is reported separately. In G16 no discarded walk diverged, so this interpretation changed no result.
5. **HOST-2 on the JavaScript model.** HOST-2 asserts identical searches and zero FAIL on the model, but not STRICT. STRICT is a G16 criterion on hardware. The model's divergence (fifty-move, the same exact-tie class) is recorded, not asserted.
6. **REF-1 implementation.** REF-1 drives the production `GpuBatchedMcts` host loop with CPU reference rounds (oracle picks, kernel semantics) through a test-only `roundSource` hook. It therefore checks the §5.3 protocol itself: all 72 G16 searches equal `BatchedMcts`, with terminal-child stops, truncations, discarded records and collisions all exercised.
7. **G12 n′.** The kernel does not return n′ per step. G12 compares Milestone 2 `GpuSelector`'s `parentVisits` with the oracle's n′, and the descent's (local index, move key) with `GpuSelector`'s.
8. **G14 terminal placement.**
   - G14 compares the tree after every batch, which is how "terminal commits in the same order" is checked.
   - The natural workload never placed a new terminal at the last record of a multi-walk round. That case comes from a hand-placed test: the mate move ranked 4th by prior at B = 4. The first and middle cases use B = 16 with ranks 1 and 8.
9. **Tables.** Tables are rebuilt by doubling (at least 64 entries) whenever rootVisits + B + 1 exceeds their length.

### 11.8 Known limitations

- **G16 and G14 fail as described**, and Phase A is not accepted.
- **No performance claim.** Rounds are sequential, there is one workgroup, and there is one readback per round. Nothing was timed except G13's diagnostic maximum round time (152–207 ms, including test setup and readback).
- **Phase A bounds:** B ≤ 256, `maxDepth` ≤ 1024, nodes ≤ 2^24.
- **Evaluator coverage:** G16 uses only the synthetic hash evaluator. Live Lc0 is outside Phase A.
- **Adapters:** two adapters on one machine; no browser.
- **G12 hook timeout:** the RTX 5060's slow device acquisition in the full run is unexplained (§3).
- **Pre-existing CRLF failures** remain in `select-wgsl.test.ts`.

### 11.9 Decision required

The approved policy and the f32 kernel cannot both hold for exactly tied f64 scores. Options:

1. **Exact tie resolution on the host (recommended; needs a spec revision of §5 and §8).**
   - The kernel also tracks the runner-up score at each step. When best − runner-up is within a conservative f32 bound derived from τ′, the kernel stops with a new NEAR_TIE status.
   - The host then performs that one walk on the CPU, with `BatchedMcts.#walk` semantics and the CPU virtual-loss map, and treats it as an ordinary record before dispatching the rest of the round.
   - This keeps exact identity with `BatchedMcts` and adds at most one round per near-tie. From G16's counts, that is 644 NEAR_TIE steps in 71,207, or about 1 %.
   - It needs a new bound derivation, kernel changes, new mutants and a G16 rerun.
2. **Change the policy:** accept admissible-divergent searches as a documented equivalence class, with zero FAIL required and divergence reported. This needs no code change; G16 would then pass on both adapters. It weakens identity with `BatchedMcts` in exact-tie positions, and the result depends on the adapter.
3. **Restrict G16's workloads** to positions without exact ties. **Not recommended:** it hides a real behaviour.

Phase B has not been started.

### 11.10 Reproducing the validation

From the worktree on `feat/milestone3-gpu-descent`, Node 24, after `npm ci`:

```powershell
npx tsc -p tsconfig.json --noEmit; npx tsc -p tsconfig.test.json --noEmit
npx vitest run                                   # CPU suite: expect 967/969 (2 pre-existing CRLF failures)
npx vitest run test/gpu-cpu/gpu-batched-host.test.ts   # REF-1, HOST-2, failure handling
npm run test:gpu                                 # G1–G16 on every hardware adapter; report under node_modules/.cache/pcz-gpu/
# One GPU file on one adapter, with its JSON records:
$env:PCZ_GPU_ADAPTER='NVIDIA GeForce RTX 5060 Laptop GPU'; $env:PCZ_GPU_BACKEND='d3d12'; $env:PCZ_GPU_REPORT_DIR="$PWD\node_modules\.cache\pcz-gpu\manual"
npx vitest run --config vitest.gpu.config.ts test/gpu/g16-search-equivalence.gpu-test.ts
git diff --exit-code b7104e9 -- src/chess src/search src/mcts src/engine src/index.ts app docs/MILESTONE2_GPU_SELECTION_SPEC.md docs/benchmarks scripts/run-gpu-tests.mjs vitest.gpu.config.ts package.json package-lock.json
```

**Preserved results** (ignored, not tracked), in `artifacts/m3-phaseA/`, with `SHA256SUMS`:
- the full GPU run directory, including per-adapter Vitest JSON and every G-test record;
- the G12 rerun;
- the full log;
- the CPU suite JSON.
