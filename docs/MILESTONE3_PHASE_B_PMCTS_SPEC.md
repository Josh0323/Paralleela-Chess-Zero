# Milestone 3 Phase B: Paper-Faithful PMCTS with GPU Particle Selection

Status: **approved (B1–B5 approved 2026-11-28; safeguards S1–S5 in §12 incorporated before implementation; terminal-trajectory amendment to B3 approved 2026-11-28, §12.6).** This document is normative for the files in §10. A change to any rule here needs a reviewed revision of this document first.

**Source.** Oren et al., *Particle Monte Carlo Tree Search*, arXiv:2605.08982 **v4** (6 Oct 2026). Equations, Algorithm 2 and Tables 1–3 were read from the rendered PDF pages (pp. 5, 6, 17, 29, 30, 34, 35) of the local copy `Paralleela-Research-Audit/Phase1/audit-sources/pmcts/pmcts-v4.pdf`. "Eq. n" and "Alg. 2 step n" below refer to that version. **Reference code** means MCTX (`google-deepmind/mctx`), which PMCTS v4 App. J.1 names as the published source of every hyperparameter except η.

**Relationship to Phase A.**
- Phase A (`docs/MILESTONE3_GPU_DESCENT_SPEC.md`) is batched PUCT with virtual loss, which is the paper's VL baseline (App. H.3, Eq. 52). It is **not changed**.
- Phase B adds a separate search that shares no statistics code with Phase A. It reuses only the chess layer, the evaluator path and the GPU device helper, all read-only.
- Phase A's τ′ error bound and its ambiguity resolution do not apply here. Phase B does no floating-point arithmetic on the GPU (§6).

## 1. Scope

| | Requirement |
|---|---|
| B-R1 | `ParticleMcts`: a CPU f64 reference for PMCTS Alg. 2 (weighted selection, expansion, retrospective reweighting, deduplication, ESS backup) |
| B-R2 | One orchestration (`ParticleMcts`) with a pluggable `ParticleSelector`. The CPU and GPU selectors consume identical integer inputs |
| B-R3 | `GpuParticleSelector`: one WGSL invocation per particle. Particles traverse the tree **concurrently and independently**, with no communication, atomics or virtual loss (paper §3.1, desideratum II) |
| B-R4 | CPU and GPU produce **bit-identical particle paths** for the same tree, thresholds, seed and iteration, verified on real WebGPU hardware |

**Where each part runs**

| Part | Runs on |
|---|---|
| Selection | GPU or CPU, chosen by the selector |
| Policy, weights, expansion, reweighting, deduplication, backup, root output | CPU, f64 |
| Chess rules | CPU (`ChessState`) |
| Inference | The `Evaluator` (ORT): at most one batched call per iteration, and none when no nonterminal leaf needs evaluation |

**Out of scope**
- GPU expansion or backup
- GPU chess rules
- Any change to the engine contract, `app/` or `src/index.ts`
- Phase A files
- Resampling (the paper leaves it to future work, §3.3)
- Sequential Halving and Gumbel noise (Gumbel scale 0.0 for board games, Table 2)
- Tree reuse
- Any speed or playing-strength claim

## 2. Algorithm (one iteration i; Alg. 2 steps 4–14)

1. **Snapshot.** For every dirty node s (§5.3), compute π_i(·|s) and the proposal π̂_i(·|s) (§4), then quantize π̂_i to integer thresholds T(s, ·) (§5.1). The tree is read-only until step 4.
2. **Weighted selection** (steps 4–6; Eq. 7).
   - Each particle n ∈ [0, N) starts at the root. At each step it draws u (§5.2), takes the first edge with u < T_a, and moves to that child.
   - The walk stops at an edge with no child (a **leaf**) or at an existing terminal child (**terminal end**). In both cases the path's last element is that edge.
   - The particle's log-weight is computed on the CPU from its path: log w = Σ_t [log π_i(a_t|s_t) − log q̂_i(a_t|s_t)], where q̂ is the quantized proposal actually sampled (§5.1).
3. **Expansion** (step 8).
   - Group the leaves by edge slot.
   - For each unique leaf: `state = parent.play(a)` and `status()`.
     - A terminal state becomes a terminal node with v = its exact value.
     - Otherwise, the state is evaluated, together with the iteration's other nonterminal unique leaves, in **at most one** `readEvaluations` call, and becomes a node with v = v_φ, M = 1 (p. 6, "M(s_{T+1}) = 1"). No call is made when every unique leaf is terminal or every particle ends at an existing terminal node.
   - New nodes are appended in ascending leaf-slot order.
4. **Retrospective reweighting** (steps 9–10; Eq. 10). For each parent s_T that has at least one newly created child, compute π_{i+1}(·|s_T) (decision B4). For each particle whose leaf was newly created: log w ← log w + log π_{i+1}(a_T|s_T) − log π_i(a_T|s_T). Terminal-end particles are not reweighted (no new pair was expanded).
5. **Deduplication** (step 11). Particles with the same final edge merge into one particle whose weight is log-sum-exp of the members' weights. The surviving particle is the one with the smallest index.
6. **Weighted backup** (steps 12–14; Eqs. 8–9; decision B3 as amended in §12.6). For every node s_t on any surviving trajectory. A frontier trajectory is s_1 … s_T, and its new leaf s_{T+1} is excluded. A terminal trajectory, which ends at a terminal node that existed before the batch, is s_1 … s_T, s_{T+1}, and includes that terminal node:
   - w̄ⁿ(s_t) = wⁿ / Σ_{m through s_t} wᵐ
   - ν_i(s_t) = Σ_n w̄ⁿ(s_t) νⁿ(s_t)
   - ESS(s_t) = 1 / Σ_n (w̄ⁿ(s_t))²
   - v ← v + (ν − v)·ESS / (M + ESS)
   - M ← M + ESS
7. **Root output** (Eqs. 50–51; App. I.3).
   - π_search = I_reg(π_θ, q̃_M)(s_1) (decision B2), and π̄ is π_search restricted to children with M > 0.
   - The move is argmax π̄. Ties go to the larger M, then the smaller `MoveId` (Project).
   - V_search = Σ π̄·q.

**Tree capacity.** N·M + 1 nodes, preallocated (Alg. 2 step 1). The edge capacity is 218 per node, the maximum number of legal chess moves (Project).

## 3. Decisions requiring approval

### B1. Two-player value perspective
- **Recommendation:**
  - Every node stores v from the perspective of **its own side to move**.
  - The edge value is q(s,a) = −v(child), and a particle's return at s_t is νⁿ(s_t) = (−1)^(T+1−t) · v(s_{T+1}).
  - Signs are applied through Stage 1 `valueForPlayer` with explicit colors, not by depth parity.
- **Justification:**
  - Eq. 3 defines q(s_t,a_t) = r + γ·v(s_{t+1}) from a single agent's viewpoint, and the paper states no two-player convention.
  - App. J.1 says hyperparameters "follow [18] as published in [36]" (MCTX), and the paper's board games run on PGX with MCTX. There, two-player alternation is expressed as discount −1, which gives exactly q = −v(child).
  - This matches the repo's existing convention (Stage 1 P7, S16–S17).
- **Origin:** Reference code + Project.

### B2. Improved-policy operator and Q normalization
- **Recommendation:** use I_reg everywhere: selection (Eq. 2), retrospective reweighting (Eq. 10) and root output (Eq. 50). The policy is π_i(a|s) ∝ π_θ(a|s)·exp(β_i(s)·q̃_i(s,a)), built as follows:
  - **Completed Q** (Eqs. 45–47): q for visited children, otherwise v_mix(s). In Eq. 46, v_φ(s) is the node's network value (its terminal value for terminal nodes), M(s,a) = M(child), and the weighted mean runs over visited children with π_θ weights.
  - **Rescaling:** q̃ = (q − min q)/max(max q − min q, 1e-8) over the node's completed Q values. This is MCTX `qtransform_completed_by_mix_value` with `rescale_values=True`.
  - **Scale:** β_i(s) = (c_visit + max_a M_i(s,a))·c_scale, with c_visit = 50 and c_scale = 0.1 (Table 1).
  - **Proposal:** π̂_i ∝ π_i^(1/η) with η = 1.5 (Eq. 7, Table 2), so log π̂ = log-softmax((log π_θ + β q̃)/η).
- **Justification:**
  - §2.2: "we adhere to the design choices of GumbelMCTS whenever possible". Table 1 names c_visit and c_scale as "Q-value Scaling for the Improved Policy" for PMCTS, and App. J.1 says they are published in MCTX, where these values imply the [0, 1] min–max rescale.
  - Eq. 50 writes I(π_θ, q), but App. H.2 says I "requires solving an optimization problem numerically" and that [18] "showed that it can be replaced by I_reg effectively". Using I_reg keeps one operator throughout.
- **Origin:** Paper (Eqs. 2, 7, 45–47; Tables 1–2), Reference code (rescale), Project (I_reg in Eq. 50).
- MCTX line numbers will be recorded from commit `428bfb7` before implementation.

### B3. Backup estimator, deduplication key and weight domain
- **Recommendation:**
  - Implement Eqs. 8–9 and Alg. 2 steps 11–14 exactly as in §2, steps 5–6.
  - A frontier trajectory is τ = (s_1, a_1, …, s_T, a_T). The new leaf s_{T+1} is initialized (v_φ or its exact terminal value, M = 1) and not updated in the same iteration.
  - **(Amended, §12.6)** A terminal trajectory ends at a pre-batch terminal node s_{T+1} and includes it. Its return there is its exact value, so v(s_{T+1}) is unchanged (asserted) and M(s_{T+1}) += ESS. Its retrospective factor is d = 1.
  - The deduplication key is the final edge slot. The tree has no transpositions (Stage 2 T2), so equal final edges ⇔ equal trajectories.
  - Weights are kept as **f64 log-weights**. Normalization uses log-sum-exp with max subtraction per node.
- **Justification:**
  - Eq. 8 and the ESS formula on p. 6 are explicit. Alg. 2 step 14 updates "every modified node s_t in the tree", and τ ends at a_T.
  - Step 11 merges duplicates "preserving weight". Log-sum-exp preserves the sum exactly in real arithmetic.
  - The log domain is required because per-step ratios can reach 2^24 (§5.1), and a product over depth ≥ 43 would overflow f64.
- **Origin:** Paper (math), Project (log domain, survivor index).

### B4. Statistics used for π_{i+1} in retrospective reweighting
- **Recommendation:**
  - π_{i+1}(·|s_T) uses the statistics after expansion and before backup.
  - Every child of s_T created in this iteration enters with M = 1 and q = −v(new child). All other children keep M_i and q_i.
  - β_{i+1}(s_T), v_mix and the rescale are then recomputed under B2 over that set.
- **Justification:**
  - Step 9 computes π_{i+1} "for every expanded pair, with updated normalizer Z_{i+1}" before the step 14 update, and p. 6 sets M(s_{T+1}) = 1.
  - The text after Eq. 10 says reweighting downweights a trajectory "relative to the alternatives represented in the batch". That requires including **all** siblings expanded in the same batch.
- **Origin:** Paper + Project (the exact M bookkeeping is not spelled out).

### B5. Discount and terminal returns
- **Recommendation:**
  - The discount magnitude is |γ| = 1, and r = 0 on every edge.
  - A terminal child's node holds its exact value (`terminalValue`), which serves as v(s_{T+1}).
  - Particles that end at an existing terminal child back up that value, with no evaluator call and no reweighting.
  - Threefold repetition and the fifty-move rule are terminal draws, as in Stage 2 D3/T7.
- **Justification:**
  - The only discount in the paper's board-game tables, 0.997, is in **Table 3**: the GumbelMCTS **self-play training** of its chess and Go networks. It is not a PMCTS search parameter.
  - Chess has a terminal-only ±1/0 outcome (Stage 1 P8), so the edge rewards in Eq. 3 are zero.
- **Origin:** Paper + Project.

## 4. Particle weighting summary

| Quantity | Definition | Where |
|---|---|---|
| Per-step ratio | log π_i(a|s) − log q̂_i(a|s) | Eq. 7, with q̂ = the quantized proposal (§5.1) |
| Path weight | Sum of per-step ratios; starts at 0 (w = 1) | Alg. 2 step 6 |
| Retrospective term | + log π_{i+1}(a_T|s_T) − log π_i(a_T|s_T), for new leaves only | Eq. 10, Alg. 2 step 10 |
| Deduplicated weight | log-sum-exp over duplicates | Alg. 2 step 11 |
| Normalized weight | Per node, over surviving particles through it | Eq. 8 |
| ESS | 1/Σ w̄² ∈ [1, particles through the node] | p. 6, Alg. 2 step 13 |

Theorem 2 (p. 6) gives a test: at N = 1 the normalized weight is 1 and ESS = 1, so the update equals single-particle MCTS with stochastic selection.

## 5. Seeded randomness and exact CPU/GPU equivalence

### 5.1 Integer proposal thresholds (CPU only, f64 → u32)
- R = 2^24. For node s with K edges in `legalMoveIds()` order, let p_a = π̂_i(a|s) (f64) and C_a = Σ_{b≤a} p_b.
- Edges are indexed a = 0 … K−1 with T_{−1} = 0, and edge a owns the integers [T_{a−1}, T_a). "Positive" means log π_i(a|s) is finite, i.e. π_θ(a|s) > 0; it is decided in the log domain, so an underflowing exp never removes support. Then:
  - a not positive: T_a = T_{a−1};
  - a is the last positive edge: T_a = R (so T_{K−1} = R, and trailing zero-probability edges keep mass 0);
  - otherwise: T_a = clamp(round(C_a·R), T_{a−1} + 1, R − #{b > a : b positive}).
- **Invariants:**
  - T is nondecreasing.
  - Every action with π_i > 0 gets mass ≥ 1/R.
  - Every action with π_i = 0 gets mass 0.
  - The masses sum to R.
- The quantized proposal is q̂(a) = (T_a − T_{a−1})/R. Its support equals that of π_i, satisfying §3.3: "any policy π̂_i whose support contains the target π_i's can be used".
- Weights use q̂, so importance sampling is exact for the proposal actually sampled. |q̂ − π̂| is bounded by about K/R per node (Project).
- The GPU never computes a probability. It receives T.

### 5.2 Counter-based draws
- Seed: the u32 `seed`. key = `hash32(seed)` (`src/engine/rng.ts:2-9`, reused unchanged).
- The counter for particle n at depth t in iteration i is c = (i·N + n)·D + t. The host requires (i + 1)·N·D ≤ 2^32, or it throws `rng-range`.
- The draw is u = `hash32(key ^ c) >>> 8` ∈ [0, R). WGSL wrapping `u32` multiplication equals `Math.imul`, so the GPU reproduces it bit-exactly.
- Distinct (i, n, t) give distinct counters. `hash32` is a bijection on u32, so distinct counters give distinct 32-bit hash outputs.
- **This does not make the 24-bit draws distinct.** u keeps only the top 24 bits, so two different counters can produce the same u (2^8 hash values share each u). Uniqueness is needed only of the counters, so that no draw input is reused. Equal u values for different particles or steps are expected and harmless; nothing depends on draws being distinct.
- i is 0-based. D is the per-particle path capacity (`maxDepth`, default 128). A walk that would need a step t ≥ D fails with `depth-overflow` on both the CPU and the GPU; it is never truncated.
- Selection picks the smallest a with u < T_a. Linear and binary scans agree because T is monotone.

### 5.3 Snapshot and dirty set
- Thresholds, π_i and log q̂ are computed at iteration start for the **dirty set**: every node on any surviving trajectory of iteration i − 1, plus every node created in it.
- Those are exactly the nodes whose children's q or M changed.
- The CPU and GPU selectors both read this one snapshot.

## 6. Numerical decision boundaries

| Decision point | Mechanism | CPU = GPU? |
|---|---|---|
| Action sampled per step | u32 compare `u < T_a` | Exact: integers only |
| Leaf or terminal end, depth | Integer child index and node kind | Exact |
| Deduplication grouping | Edge-slot equality | Exact |
| T from f64 | Computed once on the CPU and uploaded | Not recomputed on the GPU |
| Completed-Q branch | Child exists (M ≥ 1) | Exact |
| Rescale degeneracy | max(range, 1e-8) (MCTX) | CPU only |
| Root move argmax π̄ | f64 compare, then M, then `MoveId` | CPU only |

- No GPU f32 arithmetic exists in Phase B, so no error bound or ambiguity class is defined.
- Phase A's strict-equivalence rules are untouched.
- f64 results depend on the JS engine's `Math.exp` and `Math.log` (V8 in Node and Chrome). They are reproducible per engine and do not affect CPU/GPU equivalence, because both selectors consume the same T.

## 7. GPU particle selection

**Buffers (5 storage, 1 uniform).** The shader binds group 0: bindings 0–2 `var<storage, read>` (`nodes`, `child`, `thresh`), bindings 3–4 `var<storage, read_write>` (`paths`, `ends`) and binding 5 `var<uniform>` (`params`). `GpuParticleSelector.create` checks `maxStorageBuffersPerShaderStage ≥ 5`.

| Buffer | Access | Contents |
|---|---|---|
| `nodes` | read | Per node: `edgeStart`, `edgeCount`, `kind` |
| `child` | read | Child node per edge slot, or `NONE` |
| `thresh` | read | T per edge slot |
| `paths` | write | N·D edge slots |
| `ends` | write | Per particle: `length`, `endKind` (LEAF, TERMINAL), `status` |
| `params` | uniform | `nodeCount`, `edgeCount`, N, D, key, `ctrBase` = i·N·D |

**Kernel.** `@workgroup_size(64)`, `dispatchWorkgroups(ceil(N/64))`. Invocation n:
- If n ≥ N, it returns.
- Otherwise it walks from the root as in §5.2. It writes only `paths[n·D …]` and `ends[n]`.
- It has no atomics, barriers or shared mutable state, so particles run concurrently, and the result is a pure function of the inputs.

**Status codes**

| Status | Raised on |
|---|---|
| `DEPTH_OVERFLOW` | The walk reaches t = D |
| `INVALID_NODE` | A node index outside `nodeCount` |
| `EMPTY_NODE` | `edgeCount` = 0 on an expanded node |
| `TERMINAL_ROOT` | The root is terminal |

The host throws on any nonzero status.

**Host.**
- Buffers are allocated once at capacity (§2). After each iteration, `writeBuffer` uploads the dirty `nodes`, `child` and `thresh` ranges.
- One dispatch and one `mapAsync` readback of `paths` and `ends` per iteration.
- No CPU tree mutation happens while a dispatch is in flight (`reentrant-call`).

## 8. Invariants (checked by `src/pmcts/invariants.ts`, an independent checker used in tests)

- **I-B1:** M(s) ≥ 1 for every node; M never decreases; v ∈ [−1, 1]; a terminal node's v equals its exact value at all times.
- **I-B2:** After deduplication, final edges are pairwise distinct. Total weight in the log domain equals log-sum-exp of the pre-deduplication weights.
- **I-B3:** Per node, Σ w̄ = 1 within 1e-12, and 1 ≤ ESS ≤ the count of surviving particles through it.
- **I-B4:** At most one evaluator call per iteration, and none when no nonterminal leaf needs evaluation. A call has at most N states, all distinct and nonterminal.
- **I-B5:** T is monotone, T_{K−1} = R, and its support equals supp(π_i) (§5.1).
- **I-B6:** The node count is ≤ N·M + 1. Each node's edges are contiguous, in `legalMoveIds()` order.
- **I-B7:** Same (root, evaluator, N, seed, iterations) ⇒ identical `describe()`.

## 9. Tests

**CPU (`npm test`)**

| ID | What it checks |
|---|---|
| PB-POL-1/2/3 | Hand fixtures for v_mix (including no visited children), completed Q, rescale degeneracy, β and I_reg; η = 1 ⇒ π̂ = π_i |
| PB-THR-1 | §5.1 invariants, including zero-prior and 218-edge cases. An exhaustive scan of all 2^24 values of u reproduces the masses exactly (no statistical test) |
| PB-RNG-1 | Counter-range guard; draws equal `hash32` |
| PB-W-1 | Path log-weight hand fixture; N = 1 ⇒ w̄ = 1 and ESS = 1 (Theorem 2) |
| PB-RR-1 | Eq. 10 hand fixture with two siblings expanded in one batch (B4); reweighting commutes with deduplication |
| PB-DD-1 | Weight preservation under deduplication; survivor index |
| PB-ESS-1 | k equal-weight unique particles ⇒ ESS = k; Eq. 9 hand fixture |
| PB-RED-1 | Equal weights and no duplicates make Eqs. 8–9 equal Simple PMCTS's Eq. 6 (ESS = k, ν = the mean), checked exactly at the backup level. A whole search with η = 1 does not reduce exactly, because q̂ ≠ π (§12.2); this is not claimed. PB-POL-3 checks η = 1 ⇒ π̂ = π |
| PB-SIGN-1 | Mate-in-one: the mating move's q is +1 from the mover's view and is chosen; terminal ends make no evaluator call |
| PB-TERM-1 | §12.6: newly created and revisited terminal nodes, checkmate and draw, with unequal particle weights and duplicates; exact values unchanged; M += ESS only on revisits |
| PB-DET-1 | I-B7, plus different seeds give different trees |
| PB-INV-1 | The checker passes after every iteration on all Phase A fixture roots with a synthetic evaluator |

**GPU (`npm run test:gpu`, per adapter, no skips; G1–G17 unchanged and passing)**

| ID | What it checks |
|---|---|
| PB-G1 | **Path equality.** GPU `paths`, `lengths` and `ends` byte-equal the CPU selector's at **every iteration** of real searches: 6 fixture roots × N ∈ {1, 16, 64, 256} × 3 seeds, with 50, 50, 20 and 8 iterations respectively (2,304 selections). PB-G4's mirror readback runs inside it for N ≤ 64 on the first seed |
| PB-G2 | **Whole-search equality.** `ParticleMcts` with the GPU selector equals it with the CPU selector: `describe()`, per-iteration traces, `rootOutput()` and evaluator call sequences, bit-for-bit (6 roots × N ∈ {16, 64}, 20 iterations) |
| PB-G3 | Determinism: 3 repeats are byte-identical |
| PB-G4 | Mirror equality: GPU `nodes`, `child` and `thresh` read back equal the CPU encoding |
| PB-G5 | `DEPTH_OVERFLOW`, `rng-range` and capacity errors are raised, not truncated |
| PB-M1/M2 | Mutants (`u <= T_a`; counter off by one) must make PB-G1 fail |

## 10. Files (new, plus one modified document)

| File | Contents |
|---|---|
| `src/pmcts/config.ts` | Constants (η, c_visit, c_scale, R, edge capacity) and the internal ablation flags |
| `src/pmcts/policy.ts` | Completed Q, rescale, β, I_reg, π̂ |
| `src/pmcts/thresholds.ts` | §5.1 and the §5.2 draw |
| `src/pmcts/tree.ts` | Nodes (v, M, priors, children, kind) and the flat structure encoding |
| `src/pmcts/select-cpu.ts` | `ParticleSelector` interface and the CPU selector |
| `src/pmcts/backup.ts` | Reweighting, deduplication, normalization, ESS, Eq. 9 |
| `src/pmcts/particle.ts` | `ParticleMcts` orchestration and root output |
| `src/pmcts/invariants.ts`, `errors.ts`, `index.ts` | Checker, errors and exports. **Not** re-exported from `src/index.ts` |
| `src/gpu/particle-select.wgsl.ts`, `src/gpu/particle-select.ts` | Kernel and `GpuParticleSelector` (uses `src/gpu/device.ts` read-only) |
| `test/pmcts/policy.test.ts`, `thresholds.test.ts`, `backup.test.ts`, `particle.test.ts`, `terminal.test.ts` | CPU tests of §9 and §12, including PB-TERM-1 |
| `test/helpers/pmcts.ts` | Test helpers: `pathSlots`, `ScriptedSelector`, `chainTree` |
| `test/gpu/pb-particle.gpu-test.ts` | GPU tests PB-G1…G5 and PB-M1/M2 (§9) |
| `docs/MILESTONE3_PHASE_B_REPORT.md` | Phase B implementation report |
| `README.md` (modified) | Component status: Phase B implemented and hardware-tested; browser integration and live inference pending |
| `docs/PAPER_TRACEABILITY.md` (modified) | Phase B scope bullet, and the PMCTS table replaced by rows M1–M10 (M8: retrospective reweighting, Eq. 10; M9: terminal trajectories, App. D.1; M10: two-player perspective) |

**Preservation check:** `git diff --exit-code 2e7b626 -- src/chess src/search src/mcts src/engine src/index.ts app` must be empty. Every Phase A file under `src/gpu` and `test/gpu` must be byte-identical.

## 11. Implementation sequence

| Step | Work | Gate |
|---|---|---|
| 0 | Approve B1–B5; record MCTX line numbers for B2 | This document's status → approved |
| 1 | `policy.ts`, `thresholds.ts`, `config.ts` | PB-POL, PB-THR, PB-RNG |
| 2 | `tree.ts`, `backup.ts`, `select-cpu.ts`, `particle.ts`, `invariants.ts` | PB-W, PB-RR, PB-DD, PB-ESS, PB-RED, PB-SIGN, PB-DET, PB-INV. **The CPU reference is complete here** |
| 3 | WGSL kernel and `GpuParticleSelector` | PB-G1, PB-G3, PB-G4, PB-G5 on both adapters |
| 4 | Whole-search GPU path and mutants | PB-G2, PB-M1/M2; G1–G17 and the CPU suite still pass |
| 5 | Traceability rows and a short Phase B report | Preservation check (§10) |

**Cut line for Monday.** Steps 0–3 are the minimum complete deliverable: a paper-faithful CPU reference plus concurrent GPU particle traversal with proven path equality. Step 4's mutants and step 5's report are the first things to drop.

**Risks**
- An off-by-one in B4's sibling set changes the weights. PB-RR-1 pins it with a hand fixture.
- Fractional M must never reach Stage 1 `EdgeStats`, which requires integers. Phase B uses its own tree, so it doesn't.
- WebGPU `writeBuffer` alignment: the dirty ranges are u32 arrays, so offsets are multiples of 4 bytes.
- Deadline pressure: the CPU reference is the oracle for everything that follows, so it is never cut.

## 12. Safeguards incorporated before implementation (S1–S5)

### 12.1 S1: verified references, and provenance of every rule

**MCTX.** Read from the local copy at commit `428bfb7` (`Paralleela-Research-Audit/Phase1/audit-sources/mctx/`, the same commit recorded in `PAPER_TRACEABILITY.md`).

| File and lines | Statement |
|---|---|
| `qtransforms.py:88-145`, `qtransform_completed_by_mix_value` | Defaults `value_scale=0.1`, `maxvisit_init=50.0`, `rescale_values=True`, `use_mixed_value=True`, `epsilon=1e-8`. Returns `(maxvisit_init + max(visit_counts)) · value_scale · completed_qvalues` |
| `qtransforms.py:148-152`, `_rescale_qvalues` | `(q − min q)/max(max q − min q, ε)` |
| `qtransforms.py:155-166`, `_complete_qvalues` | `where(visit_counts > 0, qvalues, value)` |
| `qtransforms.py:169-194`, `_compute_mixed_value` | `(raw_value + Σvisits · Σ_visited π q / Σ_visited π)/(Σvisits + 1)`. This is Eq. 46. Line 186 clamps priors to `tiny`; we assert instead that visited ⇒ π_θ > 0 (a child exists only if it was sampled, which requires π_i > 0 ⇔ π_θ > 0) |
| `policies.py:217-227`, `gumbel_muzero_policy` | `softmax(prior_logits + completed_qvalues)`, i.e. Eq. 2 with β·q̃ |
| `tree.py:136-143`, `search.py:272` | q = r + discount·v, and the backward pass computes `leaf_value = reward + discount · leaf_value`. Core MCTX has no built-in sign rule |

**PGX.** `sotetsuk/pgx` `examples/alphazero/train.py`, `recurrent_fn`, read from `main` on 2026-11-28 (no pinned commit):

```
discount = -1.0 * jnp.ones_like(value)
discount = jnp.where(state.terminated, 0.0, discount)
```

with `reward` taken for `current_player`. This is the two-player convention behind B1: q = −v(child). MCTX's README states no two-player rule.

**Provenance of each rule**

| Rule | Paper (PMCTS v4) | Reference code | Chess adaptation | Engineering |
|---|---|---|---|---|
| Particle selection from π̂ ∝ π_i^(1/η), SIS weights | Eq. 7, Alg. 2 steps 4–6 | | | Integer thresholds (§5.1) |
| π_i = I_reg(π_θ, q) with β = (c_visit + max M)·c_scale | Eq. 2, Table 1 | `policies.py:217-227` | | |
| Completed Q, v_mix | Eqs. 45–47 | `qtransforms.py:155-194` | | Assertion in place of the `tiny` clamp |
| Min–max rescale to [0, 1] | No (only "adhere to GumbelMCTS", §2.2; App. J.1) | `qtransforms.py:141-152` | | |
| η = 1.5, c_visit = 50, c_scale = 0.1, Gumbel scale 0 | Tables 1–2 | Matches `qtransforms.py:92-93` | | |
| q = −v(child) | Not stated | PGX `train.py` | Zero-sum alternation (B1) | |
| \|γ\| = 1, r = 0, terminal values exact | Eq. 3 (form only) | PGX discount 0 at terminal | B5; Stage 2 D3 draws | |
| Retrospective reweighting | Eq. 10, Alg. 2 steps 9–10 | | | Sibling set in B4 (Project) |
| Deduplication, Eq. 8 normalization, ESS, Eq. 9 | p. 5–6, Alg. 2 steps 11–14 | | | Log-domain weights; survivor index |
| M(s_{T+1}) = 1 for new nodes | p. 6 | | | |
| I_reg for the root output | Eq. 50 writes I; App. H.2 permits I_reg | | | B2 |
| Root move argmax π̄ | Eq. 51, App. I.3 | | | Tie-break (Project) |
| Tree capacity N·M + 1 | Alg. 2 step 1 | | 218-edge bound | |

### 12.2 S2: target vs proposal distributions

Three distributions are distinct and named separately in code:

| Distribution | Definition | Role |
|---|---|---|
| **Target** π_i(·\|s) | I_reg (Eq. 2) | Every importance-weight numerator and the retrospective denominator |
| **Ideal proposal** π̂_i ∝ π_i^(1/η) | Eq. 7 | Only an intermediate used to build thresholds |
| **Quantized proposal** q̂_i(a\|s) = (T_a − T_{a−1})/R | §5.1 | The distribution actually sampled, on the CPU and the GPU |

- **The per-step ratio is π_i(a|s)/q̂_i(a|s).** It is never π_i/π̂_i.
- **Support:** supp(q̂) = supp(π_i) by construction (§5.1). This satisfies §3.3, "any policy π̂_i whose support contains the target π_i's can be used". Importance sampling is therefore exact **for q̂**.
- **No claim of exact reproduction.** Quantization does **not** reproduce π̂_i exactly. Each action's sampling probability differs from π̂_i by at most about 1/R plus the clamp adjustment; tests bound this numerically. Phase B claims only exact importance weighting with respect to q̂, and exact CPU/GPU agreement on q̂ samples.

### 12.3 S3: verified order of operations (Alg. 2, p. 17)

| Order | Alg. 2 step | Operation | Equation |
|---|---|---|---|
| 1 | 4–6 | Sampling and weight correction with π_i/q̂ | Eq. 7 |
| 2 | 8 | Expand up to N unique leaves | — |
| 3 | 9 | π_{i+1}(·\|s_T) on post-expansion statistics | Eq. 10 (right) |
| 4 | 10 | wⁿ_T ← wⁿ_T · π_{i+1}/π_i | Eq. 10 (left) |
| 5 | 11 | Merge duplicates, summing weights | p. 5 |
| 6 | 12 | Normalize per node | Eq. 8 (right) |
| 7 | 13 | ν_i(s_t), ESS(s_t) | Eq. 8 (left), p. 6 |
| 8 | 14 | v and M update | Eq. 9 |

- Eq. 10 writes the final ratio as π_{i+1}/π̂_i. Alg. 2 step 10 writes the multiplier π_{i+1}/π_i applied to a weight that already holds π_i/π̂_i. The two agree, and the code uses the step 10 form with q̂ in place of π̂.
- Steps 4 and 5 commute, because duplicates share (s_T, a_T) and so get the same factor. A test pins this.

**Tests:** PB-ORD-1 and PB-ORD-2 hand-compute a full iteration with **unequal** weights and **duplicate** trajectories, comparing against independently written arithmetic.

### 12.4 S4: two-player propagation tests

**PB-SIGN-2:** returns at odd and even depths (T + 1 − t ∈ {1, 2, 3, 4}) for terminal **wins** (checkmate delivered by the side that moved into the leaf), **losses** (the leaf's mover is mated deeper in the tree), **draws** (stalemate, fifty-move) and evaluated leaves. ν is checked against colors, not parity.

### 12.5 S5: boundary tests

| ID | What it checks |
|---|---|
| PB-THR-2 | u = T_a − 1 and u = T_a select different edges as specified; u = 0 and u = R − 1 |
| PB-THR-3 | Zero-probability actions at the start, middle and end, including trailing zero edges |
| PB-THR-4 | Concentrated distributions (one action ≈ 1 − 1e-12, the others ≈ 1e-15): every positive action keeps mass ≥ 1 |
| PB-THR-5 | 218 edges |
| PB-RNG-2 | (i + 1)·N·D = 2^32 is accepted, and 2^32 + 1 is rejected |
| PB-DEPTH-1 | A walk at exactly D steps passes; D + 1 raises `depth-overflow` on the CPU (and on the GPU in PB-G5) |

### 12.6 Terminal trajectories (amendment to B3, approved 2026-11-28)

**Source (PMCTS v4, read from the rendered PDF).**
- App. D.1 (p. 20) defines the trajectory set as "complete root-to-frontier or terminal trajectories", and Eq. 27's correction is set to d = 1 "for trajectories ending at a terminal state".
- p. 21 follows a path "to a deepest pre-batch node s* that is either terminal or has no expanded outgoing action", and Theorem 4 holds "at every pre-existing node s_t with positive reach probability".
- §2.2 defines M(s_t) as the number of backpropagation steps through s_t.

**Rule.**

| Case | Treatment |
|---|---|
| Terminal node **created** in this batch | A frontier leaf: M = 1, v = exact value. Its final action is reweighted (Eq. 27). It is not updated in its creation iteration |
| Terminal node **existing before** the batch, reached by a particle | Terminal trajectory: d = 1 (no reweighting). The node takes part in Eqs. 8–9 with return = its exact value from its own side to move. v stays exactly that value (asserted in code and in I-B1), and M += ESS |

Because all particles that reach one terminal node share its final edge, deduplication leaves one survivor there, so its ESS is 1 per iteration. Its ancestors see that survivor's full merged weight.

**Basis.** This follows App. D.1, not MCTX's visit-counting.

**Diagnostic.** In the forced-mate diagnostic (report §2), under the previous rule the mating move's M stayed at 1 while other moves accumulated visits, and its π̄ share fell. No move choice changed in those runs. No playing-strength claim is made.

**Test.** PB-TERM-1.
