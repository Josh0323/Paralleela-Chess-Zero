# Milestone 3 Phase B: Implementation Report

Phase B implements PMCTS v4 Algorithm 2 (Oren et al., arXiv:2605.08982v4) as a float64 CPU reference. Particle selection also runs concurrently on WebGPU, with exact CPU/GPU path equality. The normative specification is `docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md`; source traceability is in rows M1–M10 of `docs/PAPER_TRACEABILITY.md`.

**What this report does not claim:**
- any speedup, and any playing-strength improvement;
- reproduction of the paper's results.

No live neural-inference benchmark was run. All search tests use synthetic deterministic evaluators.

## 1. What runs where

| Part | Runs on | Code |
|---|---|---|
| Particle selection: one invocation per particle, private path region, no atomics or barriers, integer comparisons only | **GPU** (`GpuParticleSelector`) or CPU (`cpuSelector`), interchangeable | `src/gpu/particle-select.wgsl.ts`, `src/gpu/particle-select.ts`, `src/pmcts/select-cpu.ts` |
| Target policy (Eq. 2, Eqs. 45–47), proposal (Eq. 7), integer thresholds (spec §5.1) | CPU, f64 | `src/pmcts/policy.ts`, `src/pmcts/thresholds.ts` |
| Weights, expansion (at most one evaluator call per iteration; none when no nonterminal leaf needs evaluation), retrospective reweighting (Eq. 10), deduplication, Eqs. 8–9 backup, terminal trajectories (App. D.1), root output (Eqs. 50–51) | CPU, f64 | `src/pmcts/particle.ts`, `src/pmcts/backup.ts` |
| Chess rules, inference | CPU (`ChessState`); the existing `Evaluator` | Unchanged |

Both selectors plug into the same `ParticleMcts` orchestration, so the CPU and GPU searches share every other line of code.

## 2. Terminal-trajectory amendment (spec §12.6)

**Source.** PMCTS v4 App. D.1, pp. 20–21, defines trajectories as "root-to-frontier or terminal", with correction d = 1 for terminal ones, and Theorem 4 holds at every pre-existing node.

**Rule.**
- A terminal node that existed before the batch is part of its trajectory: v stays exactly its terminal value (asserted), and M += ESS.
- A terminal leaf created in the batch starts at M = 1 and is reweighted.

**Forced-mate diagnostic.** N = 16, seed 565, value 0 for every non-terminal position, 12 iterations. The previous rule was rebuilt in a scratch copy, and both versions were rerun.

| Scenario | Chosen move, every iteration | Mating move at iteration 12, previous → corrected |
|---|---|---|
| A: mate in one (F4), uniform priors | Identical (f1f8 from iteration 3) | M 1 → 10; π̄ 0.929 → 0.939; π_search 0.922 → 0.936 |
| B: mate in one, mating prior 0.002 | Identical; the mate is never sampled | Not visited; root v 0.102 → 0.096 (other terminals revisited) |
| C: every child terminal (F2) | Identical (a1a8) | M 1 → 12; π̄ 0.896 → 0.963; root v 0.853 → 0.881 |

Under the previous rule, the mating move's M stayed at 1, and in C its π̄ fell from 0.937 to 0.896 as other moves accumulated M. The correction fixes these statistics. No move choice changed in these runs, and no strength improvement is claimed.

## 3. Test results (observed 2026-11-28/29, after the amendment)

| Run | Result |
|---|---|
| `npm run typecheck` | Pass |
| `npm run build` | Pass |
| `npx vitest run test/pmcts` | 5 files, **48 passed**, 0 failed |
| `npm test` (full CPU suite) | 55 files, 1,100 tests: **1,098 passed, 2 failed** |
| `npm run test:gpu`, NVIDIA GeForce RTX 5060 Laptop GPU (d3d12) | 21 files, **141/141 passed**, 0 failed, 0 skipped |
| `npm run test:gpu`, Intel(R) Graphics (d3d12) | 21 files, **141/141 passed**, 0 failed, 0 skipped |

**The 2 CPU failures are pre-existing.** Both are in `test/gpu-cpu/select-wgsl.test.ts`: the line-ending artifact documented in the Phase A report §8. The Milestone 2 spec checkout has 1,074 CR bytes, and the file is unchanged since `2e7b626`.

The GPU totals include Phase A's G1–G17 and the 7 Phase B GPU tests.

**Equivalence.** Both GPU results are from the runner's JSON reports, run `2026-11-29T00-52-56`.

| Test | RTX 5060 | Intel Graphics |
|---|---|---|
| PB-G1: paths, lengths and ends byte-equal at every iteration of 72 searches (6 roots × N ∈ {1, 16, 64, 256} × 3 seeds) | **2,304 selections, 0 mismatches** (largest tree 1,657 nodes) | **2,304 selections, 0 mismatches** (largest tree 1,657 nodes) |
| PB-G4: GPU node, child and threshold buffers equal the CPU encoding (inside PB-G1, N ≤ 64, first seed) | Pass | Pass |
| PB-G2: GPU-selected and CPU-selected searches have identical traces, trees, root outputs and evaluator call sequences (12 searches: 6 roots × N ∈ {16, 64}, 20 iterations) | Pass (12/12) | Pass (12/12) |
| PB-G3: repeated dispatches are byte-identical | Pass | Pass |
| PB-G5: errors raised exactly where the CPU raises them | Pass | Pass |
| PB-M1/M2 mutants (`u <= T`; counter + 1) | Detected | Detected |

## 4. Deviations and project decisions

All of these are recorded in spec §3 and §12.1.

| Decision | Basis |
|---|---|
| Integer-threshold proposal q̂ (R = 2^24, full support); weights use π/q̂ | Engineering. q̂ approximates π̂; it does not reproduce it exactly |
| Min–max Q rescale | Reference code, MCTX |
| Two-player sign q = −v(child) | Reference code, PGX discount −1 |
| \|γ\| = 1 | Project. Table 3's 0.997 is for network training |
| I_reg for the root output | App. H.2 permits it |
| B4 sibling set for π_{i+1} | Project |
| Log-domain weights, survivor index, move tie-breaks, 218-edge capacity | Project |

PB-RED-1 checks the reduction to Simple PMCTS only at the backup level. A whole search with η = 1 does not reduce exactly, because q̂ ≠ π.

## 5. Limitations and integration requirements

- **Internal module.** Not exported through `src/index.ts`. No engine-contract adapter: `PuctParams` fixes `algorithm: 'puct'`. Not available in `app/`. Using it in the browser needs a contract decision by the contract and `app/` owners.
- **GPU does selection only.** Expansion, backup, policy and threshold computation, and chess rules run on the CPU. Each iteration has one dispatch and one readback, plus incremental uploads of changed nodes.
- **Not yet run in a browser.** GPU tests run through dawn.node only.
- **Not yet measured.** No live Lc0 evaluation, timing or strength measurement has been made.
- **README.** Updated to the Phase B status: concurrent GPU particle selection is implemented and hardware-tested; browser integration and live-inference evaluation are pending.

## 6. Files

All source and test files are new; no existing source or test file was modified. The only modified tracked files are documentation: `docs/PAPER_TRACEABILITY.md` (rows M1–M10) and `README.md` (status).

| Area | Files |
|---|---|
| Docs | `docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md`, `docs/MILESTONE3_PHASE_B_REPORT.md` |
| CPU PMCTS | `src/pmcts/{errors,config,policy,thresholds,tree,backup,select-cpu,particle,invariants,index}.ts` |
| GPU | `src/gpu/particle-select.wgsl.ts`, `src/gpu/particle-select.ts` |
| Tests | `test/pmcts/{policy,thresholds,backup,particle,terminal}.test.ts`, `test/helpers/pmcts.ts`, `test/gpu/pb-particle.gpu-test.ts` |

## 7. Reproducing

```sh
npm run typecheck && npm run build
npx vitest run test/pmcts
npm test        # expect only the 2 pre-existing select-wgsl CRLF failures
npm run test:gpu
PCZ_GPU_ADAPTER="NVIDIA GeForce RTX 5060 Laptop GPU" PCZ_GPU_BACKEND=d3d12 npx vitest run --config vitest.gpu.config.ts test/gpu/pb-particle.gpu-test.ts
git status --porcelain
git diff --stat 2e7b626
```

PowerShell (Windows PowerShell 5.1 or PowerShell 7). Set the environment variables before the single-adapter run, and remove them afterwards:

```powershell
npm run typecheck; if ($?) { npm run build }
npx vitest run test/pmcts
npm test
npm run test:gpu
$env:PCZ_GPU_ADAPTER = 'NVIDIA GeForce RTX 5060 Laptop GPU'; $env:PCZ_GPU_BACKEND = 'd3d12'
npx vitest run --config vitest.gpu.config.ts test/gpu/pb-particle.gpu-test.ts
$env:PCZ_GPU_ADAPTER = 'Intel(R) Graphics'
npx vitest run --config vitest.gpu.config.ts test/gpu/pb-particle.gpu-test.ts
Remove-Item Env:PCZ_GPU_ADAPTER, Env:PCZ_GPU_BACKEND
git status --short --untracked-files=all
git diff --stat 2e7b626
```
