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
| F5 | Illegal moves masked out of the policy | AZ17 Methods › Representation: "Illegal moves are masked out by setting their probabilities to zero"; AZG `MCTS.py` lines 86–90 (mask and renormalize) | `legalMoveIds()` gives the exact legal support | Not implemented; whether AZ17's text says "renormalise" is **unverified** |

## Future CPU PUCT (Stage 1+): not implemented

These rows are recorded now so each equation can later be tied to code and tests. **None is implemented in Stage 0.**

| # | Requirement | Source and exact location | Origin | Planned verification | Status |
|---|---|---|---|---|---|
| P1 | Each edge stores {N(s,a), W(s,a), Q(s,a), P(s,a)} | AGZ Methods › Search Algorithm, p. 25 | Paper | Unit test of edge initialization | Not implemented |
| P2 | Expanded edges start at N = W = Q = 0 and P = p_a | AGZ › "Expand and evaluate (Figure 2b)", p. 26 | Paper | Unit test | Not implemented |
| P3 | Selection `a_t = argmax_a (Q(s_t,a) + U(s_t,a))`, with `U(s,a) = c_puct P(s,a) √(Σ_b N(s,b)) / (1 + N(s,a))` | AGZ › "Select (Figure 2a)", p. 26 | Paper | Hand-computed scores | Not implemented |
| P4 | The value of c_puct is not published | AGZ Methods › Domain Knowledge, p. 23: "MCTS search parameters were selected by Gaussian process optimisation" | Paper | Not applicable | Not implemented; our value will be a Project choice |
| P5 | Alternative exploration schedule `c_init + log((M + c_base + 1)/c_base)` with c_init = 1.25 and c_base = 19652 | PMCTS v4 App. H.1 Eq. (40); Table 1 (App. J.3) | Paper | Unit test | Not implemented; optional |
| P6 | Backup: `N += 1`, `W += v`, `Q = W/N` along the path | AGZ › "Backup (Figure 2c)", p. 26 | Paper | Hand-traced tree | Not implemented |
| P7 | Value sign flips between plies, with each value seen from the side to move | AGZ is implicit (Domain Knowledge item 4, p. 23: board "from the perspective of the current player"); AZG `MCTS.py` lines 81, 102, 136 negate explicitly | Reference code + Project | Sign tests at path lengths 1, 2 and 3 | Not implemented; AGZ's backup text shows no explicit sign, which is an **inference** |
| P8 | Game outcome z ∈ {−1, 0, +1}, with draws counted as 0 | AZ17 Introduction | Paper | Terminal-value tests | Not implemented |
| P9 | Exact terminal values, cached and backed up without network evaluation | AZG `MCTS.py` lines 77–81 | Reference code | Unit test | Not implemented |
| P10 | Unvisited-edge tie handling when Σ_b N = 0 | AZG `MCTS.py` lines 6 and 115 (`sqrt(Ns + EPS)`); AGZ silent | Reference code + Project | Unit test | Not implemented; **open decision** |
| P11 | Root move choice `π(a|s₀) = N(s₀,a)^{1/τ} / Σ_b N(s₀,b)^{1/τ}` | AGZ › "Play (Figure 2d)", pp. 26–27 | Paper | Unit test for τ = 1 and τ → 0 | Not implemented |
| P12 | Greedy choice by visit count in evaluation | AZ17 Methods › Configuration | Paper | Unit test | Not implemented |
| P13 | Root Dirichlet noise `P = (1−ε)p + εη`, η ~ Dir(α), ε = 0.25 | AGZ Methods › Self-Play, p. 24 | Paper | Seeded statistical test | Not implemented |
| P14 | α = 0.3 for chess | AZ17 Methods › Configuration | Paper | Not applicable | Not implemented; ε = 0.25 for chess specifically is **unverified** (absent from AZ17) |
| P15 | Tree reuse between moves | AGZ › "Play", pp. 26–27 | Paper | Unit test | Not implemented |
| P16 | Virtual loss for parallel search | AGZ › "Backup", p. 26; PMCTS v4 App. H.3 ("a return of −1") | Paper | Later GPU stage | Not implemented; not used in the serial baseline |
| P17 | Whether claimable draws are terminal in search | FIDE Arts. 9.2, 9.3, 9.6; CJS semantics (R10, R11) | Project | Terminal-policy tests | **Open decision** |

### PMCTS differences, for later stages (not implemented)

| # | Concept | Source and exact location |
|---|---|---|
| M1 | Stochastic selection from a higher-entropy proposal `π̂ ∝ π^{1/η}`, with sequential-importance-sampling weights | PMCTS v4 §3.3, Eq. (7) |
| M2 | Particles and the self-normalized estimator | PMCTS v4 §2.3; App. C.3, Eq. (22) |
| M3 | No resampling ("we leave its investigation in PMCTS to future work") | PMCTS v4 §3.3 |
| M4 | Deduplication and effective sample size in the backup | PMCTS v4 §3.3, Eqs. (8)–(9) |
| M5 | Batch-parallel expansion of up to N unique leaves | PMCTS v4 Alg. 2, step 9; App. B.2; App. E.2 |
| M6 | Root action `argmax_a π̄(a|s₁)` over visited actions | PMCTS v4 App. I.3; App. H.2, Eqs. (50)–(51) |
| M7 | Q-completion for unvisited actions with v_mix (Gumbel baseline) | PMCTS v4 App. H.2, Eqs. (45)–(47) |

PMCTS v4 does not state plain-PUCT unvisited-Q initialization or a two-player sign convention. Those are **unverified** in that source.

## Unverified or unavailable claims

- AGZ statements are cited from the author preprint; the Nature typeset version was not inspected.
- The AlphaZero 2018 *Science* paper and its pseudocode, a possible origin of c_base and c_init, were **not inspected**.
- chess.js npm `latest` = 1.4.0 was confirmed with `npm view` on 2026-11-08. The npm website itself returned HTTP 403.
- The CPW perft page carries no revision date. Its counts are widely reproduced, but this project transcribed them from that single page.
