# Paper and Source Traceability

This file links each algorithmic requirement to the exact source that supports it, the code that implements it, and the test that verifies it. It is meant to support instructor review: every row says whether the behavior comes from a paper, from a library, or from this project's own engineering.

**Status legend**

| Status | Meaning |
|---|---|
| **Verified** | Implemented, with a passing automated test |
| **Implemented (untested)** | Implemented without a dedicated test |
| **Not implemented** | Planned for a later stage; the source citation is recorded so the implementation can be traced back to it |
| **Unverified source** | The claim could not be checked against the original text |

**Origin legend**

| Origin | Meaning |
|---|---|
| **Paper** | The behavior is stated in a cited paper |
| **Reference code** | The behavior is taken from a reference implementation |
| **Library** | The behavior is chess.js |
| **Project** | Our own decision |

## Scope of research claims

- The search is serial, single-threaded CPU code in one Web Worker; there is no parallel search and no GPU search.
- Milestone 2 (`docs/MILESTONE2_GPU_SELECTION_SPEC.md`) adds an internal WebGPU kernel for batched PUCT *selection* on an immutable tree snapshot, verified against Stage 1 `selectPuctAction`. It is not exported through `src/index.ts`, and neither the search nor `app/` uses it. GPU expansion, backup and virtual loss (P16) remain unimplemented in Milestone 2; PMCTS is implemented separately in Milestone 3 Phase B (next item). No full-search or full-engine speedup is claimed, and no PMCTS result is reproduced. Its selection-only benchmark is faster than the Stage 1 reference CPU loop only at large batches, and slower than a lean CPU loop at every measured batch size (spec §15.8).
- **Milestone 3 Phase B** (`docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md`, report `docs/MILESTONE3_PHASE_B_REPORT.md`):
  - Adds `ParticleMcts` (`src/pmcts/`), a float64 CPU implementation of PMCTS v4 Algorithm 2, with rows M1–M10 below.
  - Particle selection can run on the GPU (`src/gpu/particle-select*.ts`): one invocation per particle, with paths byte-identical to the CPU reference.
  - Expansion, backup, chess rules and policy computation stay on the CPU. Inference is the existing `Evaluator`.
  - It is internal: not exported through `src/index.ts`, not used by `app/`, and not available through the engine contract.
  - No playing-strength, speed or paper-result reproduction is claimed.
- The serial and batched PUCT searches described in the following items are unchanged.
- Its structure follows AGZ's Methods (select, expand and evaluate, back up). Its selection rule is MZ App. B Eq. (2): the AZ18 growing coefficient, evaluated with n = Σ_b N(s,b).
- Its numerical configuration (MZ's constants on raw [−1, 1] Q, unvisited Q = 0, deterministic tie-breaks, greedy final move) is a project choice (Deviation 10).
- The evaluator is `UniformEvaluator`, a placeholder whose outputs match LC0's uniform random backend (`network_random.cc` lines 66–86); there is no neural-network inference yet.
- The serial PUCT search does not reproduce PMCTS. PMCTS's mechanisms are implemented only by Phase B (rows M1–M10), and none of the paper's reported results are attributed to this project.
- AZG and LC0 are cited only for the conventions noted in each row; the search does not match their selection rules exactly.

## Sources inspected

| Key | Source | Exactly what was read | Date |
|---|---|---|---|
| AZ17 | Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, arXiv:1712.01815 | v1, LaTeXML HTML (`arxiv.org/html/1712.01815v1`), full text | 2026-11-08 |
| AGZ | Silver et al., *Mastering the game of Go without human knowledge*, Nature 550 (2017) | Unformatted author preprint, UCL Discovery `eprint/10045895/1/agz_unformatted_nature.pdf`; text extracted from the PDF, Methods pp. 22–27. Page numbers below refer to this preprint, not the Nature typeset version. | 2026-11-08 |
| PMCTS | Oren, Vadocz, de Vries, Böhmer, Spaan, Baier, *Particle Monte Carlo Tree Search*, arXiv:2605.08982 | **v4** (6 Oct 2026), HTML; Sections 1–3, 6 and Appendices B, H, I, J read verbatim | 2026-11-08 |
| AZG | suragnair/alpha-zero-general, `MCTS.py` | `master` at commit `f1a78e0505c614205f8c60eaa82cd644a07a84b3`; `MCTS.py` last modified in `f1c98a9b37e4b3bdddd4595966a7398829795817` (2020-05-05); 136 lines | 2026-11-08 |
| CJS | chess.js **1.4.0**, npm (`sha512-BBJgrrtKQOzF…` in `package-lock.json`) | Installed `dist/esm/chess.js` and `dist/types/chess.d.ts`; README and docs for v1.4.0 | 2026-11-08 |
| FIDE | FIDE Laws of Chess, effective 1 January 2023 | `handbook.fide.com/chapter/E012023`, Articles 3–9 | 2026-11-08 |
| CPW | Chess Programming Wiki, *Perft Results* | `chessprogramming.org/Perft_Results`, served as a read-only recovery; no revision date shown | 2026-11-08 |
| AZ18 | Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science 362:1140 (2018) | Accepted manuscript, UCL Discovery eprint 10069050; Methods › Search (p. 17), Configuration (p. 19). Supplementary Data pseudocode **not accessible** (HTTP 403) | 2026-11-09 |
| MZ | Schrittwieser et al., *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, arXiv:1911.08265 | v2 PDF (21 Feb 2020), Appendix B p. 12, Eqs. (2)–(5), read from rendered page images | 2026-11-09 |
| MCTX | google-deepmind/mctx | commit `428bfb7e1c931715cd3d74f9c65e9991afd86df8`: `action_selection.py`, `qtransforms.py`, `search.py`, `tree.py` | 2026-11-09 |
| LC0 | LeelaChessZero/lc0 | commit `bf15d558e178aa6415e40ab476bd1a3617828f1f`: `src/search/classic/params.cc`, `search.cc`, `node.h`; `src/neural/backends/network_random.cc` | 2026-11-10 |

AZ17 does **not** itself specify the search equations. Its Methods › Configuration states: *"Unless otherwise specified, the training and search algorithm and parameters are identical to AlphaGo Zero [29]"*. The PUCT equations below are therefore cited to AGZ.

## Stage 0: chess rules layer (implemented)

None of these rows is derived from AlphaZero or PMCTS. They are chess rules, library behavior, or our own engineering.

| # | Requirement | Source and exact location | Implementation | Origin | Verification | Status |
|---|---|---|---|---|---|---|
| R1 | Strictly legal move generation | CJS `_moves` (line 2354), legality via `_isKingAttacked`; FIDE Arts. 3.1–3.9 | `src/chess/state.ts` `ChessState.legalMoves` | Library | CPW perft, 7 positions (`test/chess/perft.test.ts`) | Verified |
| R2 | Castling rules: rights, path, check | FIDE Art. 3.8.2, 3.8.2.1, 3.8.2.2 | chess.js; rights checked against the FEN in `validateAndNormalizeFen` | Library + Project | `special-moves.test.ts` › castling; CPW Kiwipete castles tally | Verified |
| R3 | En passant, valid only on the next move | FIDE Art. 3.7.3.1–3.7.3.2 | chess.js | Library | `special-moves.test.ts` › en passant; CPW Position 3 e.p. tally | Verified |
| R4 | Promotion to Q, R, B or N as distinct moves | FIDE Art. 3.7.3.3 | `src/chess/move.ts` `PromotionPiece`, `validateSpec` | Library + Project | `special-moves.test.ts` › promotion; CPW Position 4 promotions tally | Verified |
| R5 | Move identity is UCI with code-unit ordering | No paper; project decision | `src/chess/move.ts` `MoveId`, `compareMoveIds` | Project | `move-representation.test.ts` | Verified |
| R6 | Reject a promotion suffix on non-promotion moves | CJS `move()` lines 2516–2518 ignore it | `move.ts` `validateSpec`; `state.ts` `play` and `replay` | Project (mitigates Library) | `special-moves.test.ts` "documents the chess.js behavior…" | Verified |
| R7 | Checkmate detection | FIDE Art. 5.1.1; CJS `isCheckmate` | `state.ts` `status` | Library | `terminal.test.ts` › checkmate | Verified |
| R8 | Checkmate takes precedence over a simultaneous draw by rule | FIDE Art. 5.1.1 and the precedence clause of Art. 9.6.2 | `state.ts` `status` (checkmate tested first) | Project | `terminal.test.ts` (mate on the 100th half-move) | Verified |
| R9 | Stalemate | FIDE Art. 5.2.1; CJS line 2271 | `state.ts` `status` | Library | `terminal.test.ts` › stalemate | Verified |
| R10 | Fifty-move rule treated as game end with no claim | CJS line 2334; FIDE Art. 9.3 requires a claim | `state.ts` `status`, `DRAW_REASON_FIDE` | Library (deviates from FIDE) | `terminal.test.ts` › fifty-move | Verified |
| R11 | Threefold repetition treated as game end with no claim | CJS line 2331; FIDE Art. 9.2 requires a claim | `state.ts` `status` | Library (deviates from FIDE) | `terminal.test.ts` › threefold | Verified |
| R12 | Repetition depends on castling rights | FIDE Art. 9.2.3.2; CJS `_computeHash` includes `_castlingKey` | chess.js | Library | `terminal.test.ts` (identical placement, different rights) | Verified |
| R13 | Repetition depends on en passant rights only when capture is possible | FIDE Art. 9.2.3 and 9.2.3.1 | chess.js hashes the en passant square when an adjacent enemy pawn exists (lines 2643–2650) | Library (approximates FIDE) | None; documented limitation | Implemented (untested) |
| R14 | Insufficient material | FIDE Art. 5.2.2, of which CJS detects a subset (lines 2273–2329) | chess.js | Library | `terminal.test.ts` › insufficient material | Verified |
| R15 | Preserve history needed for repetition | CJS `load()` resets `_positionCount` (lines 1827, 1885) | `state.ts`: state = (startFen, history), copy by replay | Project | `isolation-history.test.ts` (FEN copy versus snapshot) | Verified |
| R16 | Branch isolation | No paper; required for any tree search | `state.ts`: private chess.js per instance, `Object.freeze` | Project | `isolation-history.test.ts` › branch isolation | Verified |
| R17 | Strict FEN validation | CJS `validateFen` (line 1598) plus project checks | `state.ts` `validateAndNormalizeFen` | Project | `isolation-history.test.ts` › FEN validation | Verified |
| R18 | Normalize the en passant field of a loaded FEN | CJS line 1880 (hash uses the field verbatim) versus `fen()` (emits it only when capturable) | `state.ts` `validateAndNormalizeFen` | Project | `isolation-history.test.ts` › normalization | Verified |
| R19 | Terminal classification agrees with chess.js `isGameOver()` | CJS lines 2336–2344 | `state.ts` `status` runtime assertion | Project | Every `status()` call in the test suite | Verified |

### Paper requirements that Stage 0 prepares for but does not implement

| # | Requirement | Source and exact location | Stage 0 support | Status |
|---|---|---|---|---|
| F1 | Rules simulate positions during MCTS | AZ17 Methods › Domain Knowledge, item 2: the rules "are used during MCTS, to simulate the positions resulting from a sequence of moves" | `ChessState.play`, `legalMoves` | Prerequisite ready |
| F2 | Rules score terminal simulations | AGZ Methods › Domain Knowledge, item 1 (p. 22): rules are used "to score any simulations that reach a terminal state" | `ChessState.status` | Prerequisite ready; the value mapping belongs to Stage 1/2 |
| F3 | The network input uses a T = 8 step history | AZ17 Table S1 caption: "The first set of features are repeated for each position in a T=8-step history" | `history()` and replay make past positions recoverable | Not implemented; depends on the inference model, which is **unverified** |
| F4 | Policy over 8×8×73 = 4,672 moves | AZ17 Methods › Representation and Table S2 | `MoveSpec` carries from, to and promotion | Not implemented; the layout depends on the inference model |
| F5 | Illegal moves masked out of the policy | AZ17 Methods › Representation: "Illegal moves are masked out by setting their probabilities to zero"; AZG `MCTS.py` lines 86–90 (mask and renormalize) | `legalMoveIds()` gives the exact legal support | Not implemented as a policy mapping; the explicit normalization step is Stage 1 S15. AZ17's wording "re-normalising the probabilities for remaining moves" was verified in Stage 1 |

## Stage 1: PUCT mathematical core (implemented)

Stage 1 implements pure functions over immutable edge statistics in `src/search/`. It contains no tree, traversal loop, evaluator, Dirichlet noise, temperature, or PMCTS particle machinery.

### Sources re-verified for Stage 1 (2026-11-08)

| Key | What was inspected for Stage 1 | How |
|---|---|---|
| AGZ | Preprint pp. 22–23 (Domain Knowledge, Gaussian-process sentence), p. 25 (edge statistics), p. 26 (Select, Expand and evaluate, Backup) | `pdftotext` extraction of the UCL PDF. The PUCT equation on p. 26 was also rendered to an image and read visually, because text extraction drops the radical sign |
| PMCTS | v4 PDF (`arxiv.org/pdf/2605.08982v4`, header "arXiv:2605.08982v4 [cs.LG] 6 Oct 2026"): Algorithm 1 (p. 16), Algorithm 2 (p. 17), App. H.1 Eqs. (39)–(40) (p. 28), App. H.3 Eqs. (52)–(54) (p. 30), Table 1 (p. 34) | Each page region was rendered to an image and read visually |
| AZG | `MCTS.py` on `master` via `raw.githubusercontent.com`, 136 lines, read verbatim | The commit hash recorded above was **not** re-checked in Stage 1 |
| AZ17 | `arxiv.org/html/1712.01815v1`: Introduction (z ∈ {−1, 0, +1}, v ≈ E[z\|s]), Methods › Configuration, Methods › Representation | Fetched HTML text, read through a fetch tool rather than visually. No PUCT equation and no value-sign convention appear in AZ17 |

### Verified source statements

- **AGZ p. 26, Select:** `a_t = argmax_a (Q(s_t,a) + U(s_t,a))`, with `U(s,a) = c_puct P(s,a) √(Σ_b N(s,b)) / (1 + N(s,a))`. AGZ calls c_puct "a constant determining the level of exploration".
- **AGZ p. 26, Expand and evaluate:** each new edge is initialized to `{N = 0, W = 0, Q = 0, P = p_a}`.
- **AGZ p. 26, Backup:** `N(s_t,a_t) = N(s_t,a_t) + 1`, `W(s_t,a_t) = W(s_t,a_t) + v`, `Q(s_t,a_t) = W(s_t,a_t)/N(s_t,a_t)`. No sign or perspective is written.
- **AGZ p. 23:** "MCTS search parameters were selected by Gaussian process optimisation". No c_puct value is published.
- **AZ18 p. 17 (Methods › Search):** `U(s,a) = C(s)P(s,a)√N(s)/(1 + N(s,a))`, "where N(s) is the parent visit count and C(s) is the exploration rate, which grows slowly with search time, C(s) = log((1 + N(s) + c_base)/c_base) + c_init, but is essentially constant during the fast training games". The text gives no values for c_base or c_init.
- **MZ App. B Eq. (2), p. 12:** `argmax_a [Q(s,a) + P(s,a)·√(Σ_b N(s,b))/(1 + N(s,a))·(c1 + log((Σ_b N(s,b) + c2 + 1)/c2))]`; "In our experiments, c1 = 1.25 and c2 = 19652". It also states that in two-player zero-sum games "the value functions are assumed to be bounded within the [0, 1] interval", and it normalizes Q by the tree's minimum and maximum (Eq. (5)).
- **PMCTS v4 App. H.1 Eq. (40):** `π_i^PUCT(s) := argmax_a q_i(s_t,a) + π_θ(a|s_t) (c_init + log((M_i(s) + c_base + 1)/c_base)) √M_i(s_t) / (1 + M_i(s_t,a))`.
- **PMCTS v4 App. H.3 Eq. (54)** restates the coefficient as `C_i(s_t) := c_init + log((M_i(s_t) + c_base + 1)/c_base)` and calls it "the PUCT formula [17]".
- **PMCTS v4 App. A** defines `M_i(s_t)` as the "visit count (or effective visit count in PMCTS) in the tree for state s_t at iteration i". This is a node count, not literally Σ_b N(s,b).
- **PMCTS v4 Table 1:** c_base = 19652 and c_init = 1.25, listed under "PUCT (used by Virtual Means / Losses)". These configure the paper's PUCT baselines.
- **PMCTS v4 Algorithms 1 and 2** sample trajectories from a stochastic policy π_i (Alg. 2: proposal π̂_i with importance weights). They use running-mean value updates with N(s_t) or ESS(s_t), not argmax PUCT. **Simple PMCTS and PMCTS are therefore not serial PUCT**, and Stage 1 implements neither.
- **AZG `MCTS.py`:**
  - Line 112 uses `Qsa + cpuct·Ps·sqrt(Ns)/(1+Nsa)`.
  - Line 115 uses `cpuct·Ps·sqrt(Ns + EPS)` for unvisited edges, with the comment `# Q = 0 ?`, and line 6 sets `EPS = 1e-8`.
  - Lines 117–119 break ties with a strict `>` in action-index order.
  - Lines 81, 102 and 136 return `-v`, and the docstring at lines 67–69 explains: "if v is the value of a state for the current player, then its value is -v for the other player".
  - Lines 101 and 135 make `Ns[s]` start at 0 at expansion and grow by one per child backup, so `Ns[s] = Σ_a Nsa[(s,a)]`.
  - Lines 91–98 replace an all-zero masked policy with a uniform one.
- **AZ17 Methods › Representation:** "Illegal moves are masked out by setting their probabilities to zero, and re-normalising the probabilities for remaining moves."

### Stage 1 traceability

| # | Operation | Mathematical definition | Source and exact location | Implementation | Independent test | Origin |
|---|---|---|---|---|---|---|
| S1 | Edge statistics | Store P, N and W; Q is derived and not stored | AGZ p. 25 lists {N, W, Q, P} | `src/search/edge.ts` `EdgeStats`, `createEdgeStats` | `edge.test.ts` › createEdgeStats rejects… | Paper (Q derivation is Project) |
| S2 | Edge invariants | P ∈ [0,1]; N a safe nonnegative integer; N = 0 ⇒ W = 0; \|W\| ≤ N | Bound follows from values in [−1, 1] (AZ17 z, AZG docstring) | `edge.ts` `assertEdgeStats` | `edge.test.ts`, 12 rejection cases including \|W\| = N + ε | Project |
| S3 | Edge initialization | N = 0, W = 0, P = p_a | AGZ p. 26, Expand and evaluate | `edge.ts` `initialEdgeStats` | `edge.test.ts` › initialEdgeStats | Paper |
| S4 | Mean value | Q = W/N for N > 0, and undefined (rejected) for N = 0 | AGZ p. 26, Backup | `edge.ts` `meanActionValue` | `edge.test.ts` › visit-count updates (hand trace 0.5, 0.125, 5/12) | Paper |
| S5 | Unvisited Q in selection | Caller supplies `unvisitedValue`; 0 reproduces AGZ and AZG | AGZ p. 26 (Q = 0 at expansion); AZG line 115 | `select.ts` `PuctOptions.unvisitedValue` | `select.test.ts` › fixture 10 | Paper (value 0); nonzero values are Project |
| S6 | Single-edge backup | N ← N + 1, W ← W + v_parent | AGZ p. 26, Backup | `edge.ts` `applyEdgeBackup` | `edge.test.ts` › visit-count updates | Paper |
| S7 | Constant coefficient | C = c_puct > 0; no default value exported | AGZ p. 26; value unpublished (p. 23) | `exploration.ts` `explorationCoefficient` with `kind: 'constant'` | `exploration.test.ts` › constant schedule | Paper (formula); value always Project |
| S8 | Dynamic coefficient | C(n) = c_init + ln(1 + (n + 1)/c_base) | AZ18 Methods › Search, p. 17 (form); MZ App. B Eq. (2), p. 12 (form evaluated with Σ_b N(s,b)); restated by PMCTS v4 Eqs. (40), (54) for its PUCT baselines | `exploration.ts` `explorationCoefficient` with `kind: 'pmcts-dynamic'` | `exploration.test.ts` › C(0), C(3), C(c_base), natural-log check, finite coefficients at float64 boundaries | Paper (AZ18, MZ; n = Σ_b N(s,b) as in MZ Eq. (2)); natural log as in MCTX `jnp.log` (Reference code); overflow-safe branch is Project |
| S9 | Published PUCT constants | c_init = 1.25, c_base = 19652 | MZ App. B, p. 12 ("c1 = 1.25 and c2 = 19652"); reused in PMCTS v4 Table 1, p. 34, for its Virtual Loss/Mean baselines; MCTX defaults | `exploration.ts` `PMCTS_V4_TABLE1_PUCT` (historical name; renaming deferred) | `exploration.test.ts` › records the Table 1 values | Paper (values); their use with Q in [−1, 1] as the Milestone 1 default is Project (Deviation 10) |
| S10 | Parent visit total | n = Σ_b N(s,b) | AGZ p. 26; AZG lines 101 and 135 | `select.ts` `parentVisitCount` | `select.test.ts` › fixture 5a (catches n + 1), 5b (catches edge count), 5c (empty array) | Paper; `parentVisitCount([])` returning the empty sum 0 is Project |
| S11 | PUCT score | Q + C·P·√n/(1 + N) | AGZ p. 26 (constant C); MZ App. B Eq. (2) (growing C) | `select.ts` `scorePuctEdges` | `select.test.ts` › fixtures 1, 2, 11 and 15 | Paper; evaluating U as C·(P·√n/(1 + N)) and rejecting nonfinite U or scores are Project |
| S12 | Argmax and tie-break | Max score; ties go to the larger P, then the smaller MoveId (code-unit order) | No cited paper specifies ties | `select.ts` `selectPuctAction` | `select.test.ts` › fixture 4, all permutations, and a one-ulp non-tie | Project |
| S13 | First selection at n = 0 | Formula evaluated unchanged (all U = 0, all scores equal), so the tie-break picks the highest prior | AGZ silent; AZG line 115 reaches the same choice through `sqrt(Ns + EPS)` but breaks ties by index | `select.ts` `selectPuctAction` | `select.test.ts` › fixture 3 | Reference code + Project |
| S14 | Prior validation | Each P finite and in [0, 1]; \|Σ P − 1\| ≤ 1e-6; never rescaled implicitly | Tolerance is not from any source | `priors.ts` `validatePriorDistribution`, `PRIOR_SUM_TOLERANCE` | `priors.test.ts` › 1 ± 9e-7 accepted, 1 ± 1.1e-6 rejected | Project |
| S15 | Explicit normalization | p_i = w_i / Σ w, summed left to right; an all-zero vector is rejected | AZ17 Representation (mask and re-normalise); AZG lines 86–98 | `priors.ts` `normalizePriors` | `priors.test.ts` › [1, 3] → [1/4, 3/4] | Paper; rejecting the all-zero case **deviates** from AZG's uniform fallback |
| S16 | Value perspective | Every value is for the player to move at the state it describes; the opponent sees −v | AGZ p. 6 ("z_t = ±r_T is the game winner from the perspective of the current player at step t"; no backup sign is written); AZG lines 67–69, 81, 102, 136 negate explicitly; LC0 `node.h` lines 284–286 store values from the perspective of the player who just moved | `value.ts` `valueForPlayer`, `PerspectiveValue` | `backup.test.ts` › valueForPlayer | Paper (perspective) + Reference code (sign) |
| S17 | Path backup | Edge t gets the leaf value from the perspective of s_t's mover, i.e. (−1)^(L−t) v for alternating players | AGZ p. 26 (update), AZG (sign) | `value.ts` `backupPath` | `backup.test.ts` › fixtures 6–9: depths 1–8, depth 2 with N, W and Q asserted for fresh and accumulated edges, shared edge | Reference code + Project (explicit colors) |
| S18 | Perspective validation | Path colors must alternate, and the leaf color must be the opponent of the last edge's color | Not from any source | `value.ts` `backupPath` | `backup.test.ts` › invalid backup inputs | Project |
| S19 | Terminal values | Checkmate gives −1 to the side to move; every draw reason gives +0 | AZ17 p. 3 and AZ18 p. 3 ("−1 for a loss, 0 for a draw, and +1 for a win"); AZ17 Domain Knowledge item 2 (p. 12) and AGZ p. 22, item 1 (the rules score terminal simulations); AZG `MCTS.py` lines 77–81 only for exact terminal backup without a network call (AZG `Game.py` lines 69–70 encode a draw as a "small non-zero value", not 0) | `value.ts` `terminalValue` | `backup.test.ts` › real fool's mate [−1, +1, −1, +1] and real stalemate | Paper (values); Reference code (terminal caching) |

### Deliberate deviations and unresolved points

1. **Q is derived, not stored.** AGZ stores Q alongside W and N. Deriving it removes a redundant statistic that could drift; the values are identical.
2. **The all-zero masked policy is rejected.** AZG substitutes a uniform distribution and logs an error. Stage 1 throws instead, so a broken evaluator or policy mapping cannot be hidden.
3. **n versus M_i(s): two separate questions.**
   - **Serial PUCT (settled).** Stage 1 follows AGZ p. 26 and uses n = Σ_b N(s,b), the total visits of the outgoing edges, for both coefficient schedules. It never uses n + 1. AZG tracks the same quantity as `Ns[s]` (lines 101 and 135). Fixture 5a fails if n + 1 is substituted.
   - **PMCTS and mctx visit accounting (resolved).** PMCTS v4 §2.2 (p. 3) defines M_i(s_t) as "the number of prior backpropagation steps M_i(s_t) through each node s_t", with M_i(s_t,a) computed from M_i(s_{t+1}), and §3.3 (p. 6) sets "M(s_{T+1}) = 1" for a newly expanded node (App. A, p. 16, adds "or effective visit count in PMCTS"). MCTX, which PMCTS names as the basis of its PUCT baselines (App. H.3, H.5), starts every node, including the root, at `node_visits = 1` and adds 1 per backup (`search.py` lines 330, 385, 280), so its parent count is 1 + Σ_b N(s,b). Fixture 5a and the audit's worked example 1 show that the difference can change the selected action.
   - **Consequence.** The `pmcts-dynamic` option is the AZ18/MZ coefficient evaluated with MZ's Σ_b N(s,b): it matches MZ Eq. (2) exactly and does not match the visit accounting of PMCTS or its mctx-based baselines. Stage 1 claims to reproduce neither. Whether AZ18's "parent visit count" N(s) includes the expanding visit is unresolved, because its pseudocode was not accessible.
4. **Base of the logarithm: not stated in the papers.** AZ18, MZ and PMCTS write "log" without a base. Stage 1 uses the natural logarithm, as MCTX does (`jnp.log`, `action_selection.py` line 76).
5. **Values outside [−1, 1] are rejected.** This follows from AZ17's outcome range and AZG's docstring. A future evaluator with another range must be rescaled before backup.
6. **Claimable draws are scored 0 when `GameStatus` reports them.** Stage 2 resolves P17: the search treats threefold repetition and the fifty-move rule as terminal at chess.js's thresholds (decision D3, row T7).
7. **No default c_puct.** AGZ does not publish one. Every caller must choose a value, and that value will be recorded as a Project choice.
8. **Finite results are guaranteed or rejected.** These are Project decisions; no cited source addresses floating-point range.
   - U is computed as C·(P·√n/(1 + N)). The bracketed factor is at most √(2^53) ≈ 9.5e7, so only a U that is itself beyond the float64 range can overflow.
   - Such a U, and any nonfinite score, raises `non-finite-result` instead of returning `Infinity` (fixture 15).
   - For the dynamic coefficient, a finite c_base small enough that (n + 1)/c_base overflows switches to ln(n + 1) − ln(c_base), which is equal to within float64 rounding. The coefficient is therefore always finite for validated inputs (exploration "finite coefficients at float64 boundaries").
9. **`parentVisitCount([])` returns 0.** It is an accounting helper whose empty sum is 0. Deciding whether a state is selectable belongs to `scorePuctEdges` and `selectPuctAction`, which reject an empty action set with `empty-action-set` (fixture 5c).
10. **Value scale used with the published constants (Project configuration).** The UI and tests use `PMCTS_V4_TABLE1_PUCT` (c_init = 1.25, c_base = 19652) with raw Q in [−1, 1] and `unvisitedValue: 0`. MZ App. B states that two-player values lie in [0, 1] and normalizes Q (Eq. (5)); MCTX normalizes Q to [0, 1] using the parent value and visited siblings (`qtransforms.py` lines 54–85); PMCTS v4 App. H.3 follows MCTX. No inspected source uses these constants on [−1, 1].
    - Since argmax(Q + C·u) = argmax((Q + 1)/2 + (C/2)·u), the current setting selects exactly as an unnormalized [0, 1]-value rule with the coefficient halved (0.625 at n = 0 to 0.645 at n = 799).
    - This affine equivalence does **not** establish equivalence with MZ's or MCTX's min-max normalization, which rescales Q by data-dependent bounds; under MCTX normalization the audit's worked example 2 selects a different action.
    - This is the Milestone 1 baseline and is not described as AlphaZero, MuZero, mctx or PMCTS hyperparameters. AlphaZero's own value scale is unresolved because the AZ18 pseudocode was not accessible.

## Stage 2: serial MCTS and engine-contract adapter (implemented)

`src/mcts/` implements `docs/STAGE2A_MCTS_SPEC.md`: `SerialMcts`, a tree over Stage 1's selection and backup, and `createSerialPuctSearch()`, the engine contract's `Search`. The specification holds the verified source statements (Q1–Q16), decisions D1–D19, invariants I1–I13, and fixtures F1–F13 that the rows below cite.

In this section, F1–F13 are the specification's fixtures (its §13). They are not the Stage 0 paper rows F1–F5 above, which keep their meaning everywhere else in this document.

The search is contract-compatible but not yet active in the UI. `app/engine/registry.ts` still uses `createRandomMover()`, and `app/public/models.json` lists no model (spec §9.6).

| # | Behavior | Source | Origin | Fixture |
|---|---|---|---|---|
| T1 | A tree whose nodes have edges for all legal actions | AGZ p. 25 (Q1) | Paper | F1, I1 |
| T2 | No transposition merging; node identity is the history | AZG keys by board (Q13), not followed; AGZ's TT (Q6) is unspecified | Project | F3, F6 |
| T3 | Leaves are expanded on the first visit, and edges start at N = W = 0 with P = p_a | AGZ p. 26 (Q3), p. 27 (Q5) | Paper | F1, F5 |
| T4 | Selection delegates to `selectPuctAction` with n = Σ_b N(s,b) | AGZ p. 26; Stage 1 S10–S13 | Paper + Project | F1, F4, F5, F6 |
| T5 | Backup over the whole path via `backupPath`, with alternating signs | AGZ p. 26 (Q4); AZG lines 67–69 | Paper + Reference code | F5, I5, I6 |
| T6 | Rules determine termination and score terminal leaves; no evaluator call | AZ17 item 2 (Q8); AGZ p. 22; AZG lines 77–81 | Paper + Reference code | F2, F3, F4, I9 |
| T7 | Threefold repetition and the fifty-move rule are terminal draws | AZ17 Representation (Q9); CJS (R10, R11); deviates from FIDE Arts. 9.2, 9.3 | Paper + Library | F2, F3 |
| T8 | Checkmate takes precedence over a simultaneous fifty-move draw | FIDE Art. 5.1.1; Stage 0 R8 | Project | F2 |
| T9 | Pre-root history counts toward repetition, including through the snapshot the UI sends | AZ17 Table S1 (Q12) motivates history; mechanism is Stage 0 R15 | Project + Contract | F3 |
| T10 | The root is evaluated at creation, not as a simulation; `nodes` counts simulations | AZG differs (Q15) | Project | F1, F9, I3 |
| T11 | A terminal root throws `terminal-root` for simulation and move choice | — | Project | F4, F12 |
| T12 | Unvisited Q is `unvisitedValue` in selection and `null` in core reports; mapped to a number at the contract boundary | AGZ p. 26 (Q3); Stage 1 S5; `RootChild.q: number` | Paper + Project + Contract | F1, F2, F9 |
| T13 | Evaluator: contract type, batch of one, exact legal support, validated and never rescaled; WDL validated | AZ17 Representation (mask and renormalize); Stage 1 S14; `contract.ts` | Contract + Project | F7 |
| T14 | Atomic simulations, including across the awaited evaluation; trace built before a nonthrowing commit | — | Project | F7 (including the backup-failure and successful-commit cases), F8, I10; commit structure by review |
| T15 | Greedy final move by visit count with a deterministic tie-break | AZ17 Configuration (Q11); AZG breaks ties randomly (Q16); `moveTemperature: 0` | Paper + Project + Contract | F2, F5, F9 |
| T16 | π at τ = 1 over root visits | AGZ pp. 26–27 | Paper | report tests |
| T17 | Leaf value v = w − l from the contract's side-to-move WDL | AZ17 p. 3: v ≈ E[z\|s] with z ∈ {−1, 0, +1}, so E[z] = w − l; LC0 `node.h` line 168 `GetQ = wl + draw_score·d` with default draw score 0 (`params.cc` line 605); WDL is Contract | Paper + Reference code + Contract | F5 WDL variant, I13 |
| T18 | Cooperative cancellation at simulation boundaries; an aborted search still returns a legal move; a zero-simulation abort returns the highest-prior move and runs no simulation (roots with two or more legal moves; one legal move follows U4 and U9) | `contract.ts` `SearchOptions`; `registry.ts` TODO | Contract + Project | F10 (cases a and e) |
| T19 | Unsupported temperatures, algorithms and backends are rejected, not ignored | — | Project | F12 |
| T20 | Progress callbacks run after the commit; a throwing `onProgress` or `yieldNow` rejects the search unchanged and stops all further work | `contract.ts` `SearchOptions` | Contract + Project | F13 |
| T21 | The invariant checker is an independent oracle with its own arithmetic; production traversal has none | — | Project | §10.1, I12, criterion 4 |

## Planned CPU search (Stage 2+)

Rows P1–P10 are implemented by Stage 1, and Stage 2 implements P9's caching, P11 at τ = 1, P12, and the P17 decision. The rows keep their original numbering for reference.

| # | Requirement | Source and exact location | Origin | Planned verification | Status |
|---|---|---|---|---|---|
| P1 | Each edge stores {N(s,a), W(s,a), Q(s,a), P(s,a)} | AGZ Methods › Search Algorithm, p. 25 | Paper | Unit test of edge initialization | Verified in Stage 1 (S1) |
| P2 | Expanded edges start at N = W = Q = 0 and P = p_a | AGZ › "Expand and evaluate (Figure 2b)", p. 26 | Paper | Unit test | Verified in Stage 1 (S3, S5) |
| P3 | Selection `a_t = argmax_a (Q(s_t,a) + U(s_t,a))`, with `U(s,a) = c_puct P(s,a) √(Σ_b N(s,b)) / (1 + N(s,a))` | AGZ › "Select (Figure 2a)", p. 26 | Paper | Hand-computed scores | Verified in Stage 1 (S11) |
| P4 | The value of c_puct is not published | AGZ Methods › Domain Knowledge, p. 23: "MCTS search parameters were selected by Gaussian process optimisation" | Paper | Not applicable | Confirmed; no default is exported (S7) |
| P5 | Growing exploration schedule `c_init + log((n + c_base + 1)/c_base)` with c_init = 1.25 and c_base = 19652 | AZ18 p. 17 (form); MZ App. B Eq. (2), p. 12 (form and values); reused in PMCTS v4 Eq. (40) and Table 1 | Paper | Unit test | Verified in Stage 1 (S8, S9) |
| P6 | Backup: `N += 1`, `W += v`, `Q = W/N` along the path | AGZ › "Backup (Figure 2c)", p. 26 | Paper | Hand-traced tree | Verified in Stage 1 (S6, S17) |
| P7 | Value sign flips between plies, with each value seen from the side to move | AGZ p. 6 (z_t "from the perspective of the current player") and p. 23 (Domain Knowledge item 4); AZG `MCTS.py` lines 81, 102, 136 negate explicitly | Paper + Reference code | Sign tests at path lengths 1, 2 and 3 | Verified in Stage 1 (S16, S17); AGZ's backup text still shows no explicit sign |
| P8 | Game outcome z ∈ {−1, 0, +1}, with draws counted as 0 | AZ17 Introduction | Paper | Terminal-value tests | Verified in Stage 1 (S19) |
| P9 | Exact terminal values, cached and backed up without network evaluation | AZG `MCTS.py` lines 77–81 | Reference code | Unit test | Value and backup verified in Stage 1 (S19); caching verified in Stage 2 (T6, F2) |
| P10 | Unvisited-edge tie handling when Σ_b N = 0 | AZG `MCTS.py` lines 6 and 115 (`sqrt(Ns + EPS)`); AGZ silent | Reference code + Project | Unit test | Verified in Stage 1 (S13) |
| P11 | Root move choice `π(a|s₀) = N(s₀,a)^{1/τ} / Σ_b N(s₀,b)^{1/τ}` | AGZ › "Play (Figure 2d)", pp. 26–27 | Paper | Unit test for τ = 1 and τ → 0 | τ = 1 (`visitDistribution`) and greedy τ → 0 implemented in Stage 2 (T15, T16); τ ≠ 0 move sampling not implemented (Stage 2C) |
| P12 | Greedy choice by visit count in evaluation | AZ17 Methods › Configuration | Paper | Unit test | Implemented in Stage 2 (T15) |
| P13 | Root Dirichlet noise `P = (1−ε)p + εη`, η ~ Dir(α), ε = 0.25 | AGZ Methods › Self-Play, p. 24 | Paper | Seeded statistical test | Not implemented |
| P14 | α = 0.3 for chess | AZ17 Methods › Configuration | Paper | Not applicable | Not implemented; ε = 0.25 for chess specifically is **unverified** (absent from AZ17) |
| P15 | Tree reuse between moves | AGZ › "Play", pp. 26–27 | Paper | Unit test | Not implemented |
| P16 | Virtual loss for parallel search | AGZ › "Backup", p. 26; PMCTS v4 App. H.3 ("a return of −1") | Paper | Later GPU stage | Not implemented; not used in the serial baseline |
| P17 | Whether claimable draws are terminal in search | FIDE Arts. 9.2, 9.3, 9.6; CJS semantics (R10, R11) | Project | Terminal-policy tests | **Resolved in Stage 2** (D3, T7): terminal at chess.js thresholds, deviating from FIDE claim rules |

### PMCTS (Milestone 3 Phase B, implemented)

Specification: `docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md`, whose §12.1 classifies every rule by provenance.

Sources:
- PMCTS v4, read from the rendered PDF pages 3, 5, 6, 17, 20, 21, 29, 30, 34 and 35.
- MCTX at `428bfb7`: `qtransforms.py:88-194`, `policies.py:217-227`, `tree.py:136-143`, `search.py:272`.
- PGX `examples/alphazero/train.py` `recurrent_fn` (read from `main` on 2026-11-28, not pinned to a commit), for the two-player discount −1.

| # | Concept | Source and exact location | Implementation | Verification | Origin | Status |
|---|---|---|---|---|---|---|
| M1 | Stochastic selection from the higher-entropy proposal π̂ ∝ π^(1/η), η = 1.5, with SIS weights π/proposal | PMCTS v4 §3.3, Eq. (7); Table 2 | `policy.ts` `nodePolicy`; `thresholds.ts` `quantizeProposal`; `particle.ts` `#readSelection` | `policy.test.ts` PB-POL-3; `thresholds.test.ts` PB-THR-1…5; PB-ORD-1 | Paper; the integer quantization is Project (spec §5.1, §12.2): weights use π/q̂, where q̂ is the sampled quantized proposal, with full support. q̂ ≠ π̂ exactly | Verified |
| M2 | Particles and the self-normalized estimator, per node | PMCTS v4 §2.3; Eq. (8); Alg. 2 step 12 | `backup.ts` `nodeBackups` | `backup.test.ts` PB-ESS-1, PB-W-1 | Paper; log-domain weights are Project | Verified |
| M3 | No resampling | PMCTS v4 §3.3 | None (by design) | — | Paper | Implemented as specified |
| M4 | Deduplication and ESS backup: v ← v + (ν − v)·ESS/(M + ESS), M ← M + ESS | PMCTS v4 §3.3, Eqs. (8)–(9); Alg. 2 steps 11–14 | `backup.ts` `deduplicate`, `nodeBackups`, `updatedStatistics` | PB-DD-1, PB-ESS-1, PB-RED-1, PB-ORD-1 | Paper; the survivor is the smallest particle index (Project) | Verified |
| M5 | Batch expansion of up to N unique leaves | PMCTS v4 Alg. 2 step 8 | `particle.ts` `#iterate` (at most one `readEvaluations` call per iteration; none when no nonterminal leaf needs evaluation) | I-B4 (`invariants.ts`); PB-ORD-1 | Paper | Verified |
| M6 | Root action argmax π̄(a\|s₁) over visited actions | PMCTS v4 Eqs. (50)–(51); App. I.3 | `particle.ts` `rootOutput` | PB-SIGN-1 | Paper; the tie-break is Project | Verified |
| M7 | Completed Q with v_mix, the [0, 1] rescale, and β = (c_visit + max M)·c_scale | PMCTS v4 Eqs. (2), (45)–(47); Table 1; MCTX `qtransforms.py:88-194` | `policy.ts` `mixedValue`, `nodePolicy` | PB-POL-1, PB-POL-2 | Paper; the rescale is Reference code | Verified |
| M8 | Retrospective reweighting with π_{i+1} on post-expansion statistics | PMCTS v4 Eq. (10); Alg. 2 steps 9–10; App. D.1 Eq. (27) | `particle.ts` `#commit` | PB-ORD-1 (hand-derived factors), PB-ORD-2 | Paper; the sibling set (B4) is Project | Verified |
| M9 | Terminal trajectories: a pre-batch terminal node is on its trajectory (d = 1, M += ESS, exact value unchanged); a newly created terminal leaf starts at M = 1 | PMCTS v4 App. D.1, pp. 20–21; §2.2 | `particle.ts` `#commit`; I-B1 | `terminal.test.ts` PB-TERM-1; PB-SIGN-2 | Paper (spec §12.6) | Verified |
| M10 | Two-player value perspective q = −v(child); \|γ\| = 1, r = 0, exact terminal values | Not stated in PMCTS v4; PGX `train.py` uses discount −1 (0 at terminal states) | `particle.ts` `perspective`, `terminalValue` | PB-SIGN-2 (depths 1–4: wins, losses, stalemate and fifty-move draws) | Reference code + Project (B1, B5) | Verified |

**GPU particle selection (Phase B).** `src/gpu/particle-select.wgsl.ts` and `particle-select.ts` implement selection only. The kernel uses integer comparisons only, with one invocation per particle and no atomics or barriers (PMCTS v4 §3.1, "independently in parallel").
- **PB-G1:** byte-equality with the CPU selector at every iteration of real searches.
- **PB-G2:** whole-search equality.
- Both were run on an NVIDIA RTX 5060 Laptop GPU and Intel Graphics (D3D12); see the Phase B report.

PMCTS v4 App. H.3 (p. 30) specifies unvisited-Q handling for its PUCT baselines: "the Q values of unvisited actions are completed with the value prediction v_φ(s) and normalized after virtual losses are added. After normalization, the normalized Q-values for unvisited actions are set to 0". This is consistent with MCTX `qtransform_by_parent_and_siblings` (`qtransforms.py` lines 54–85), where an unvisited action receives the minimum and normalizes to 0. It differs from this project's raw `unvisitedValue` (0 on [−1, 1]). PMCTS's own selection uses GumbelMCTS completed Q (v_mix, App. H.2 Eqs. (45)–(47)). PMCTS v4 does not state a two-player sign convention. Phase B takes it from PGX's AlphaZero example (row M10), as Reference code + Project.

## Unverified or unavailable claims

- AGZ statements are cited from the author preprint; the Nature typeset version was not inspected. In Stage 1, `nature.com/articles/nature24270` redirected to a login endpoint and was not readable.
- mctx, which PMCTS v4 App. H.3 and H.5 name as the basis of its PUCT baselines, was inspected at commit `428bfb7` (MCTX).
- The AlphaZero 2018 *Science* accepted manuscript was inspected (AZ18). Its Supplementary Data pseudocode, which would show whether N(s) includes the expanding visit, AlphaZero's value scale and its unvisited-child value, was **not accessible** (HTTP 403, 2026-11-09).
- chess.js npm `latest` = 1.4.0 was confirmed with `npm view` on 2026-11-08. The npm website itself returned HTTP 403.
- The CPW perft page carries no revision date. Its counts are widely reproduced, but this project transcribed them from that single page.
