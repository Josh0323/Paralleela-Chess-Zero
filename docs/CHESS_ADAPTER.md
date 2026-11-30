# Chess-State Adapter

Stage 0 of the CPU PUCT baseline. This document describes `src/chess/`, the rules layer that the CPU search (Stage 1+), the ONNX evaluator, and the browser UI will build on.

Library: **chess.js 1.4.0** (BSD-2-Clause), pinned exactly in `package.json` and `package-lock.json`. Every chess.js behavior cited below was confirmed by reading the installed `node_modules/chess.js/dist/esm/chess.js`; line numbers refer to that file.

Since milestone 3 the rules run on our own mailbox move generator (`src/chess/mailbox/`), which reproduces these chess.js semantics exactly. chess.js still validates and normalizes FENs and writes SAN, and the tests compare the generator against it. The chess.js line numbers below therefore still specify the behavior.

## 1. State representation

A `ChessState` is the pair **(startFen, history)**:

| Field | Meaning |
|---|---|
| `startFen` | Canonical six-field FEN that the history starts from |
| `history()` | Frozen list of `MoveId`s played since `startFen` |

Each state holds, in ECMAScript `#private` fields, an immutable record of its position (mailbox board, side to move, castling rights, en passant square, move counters and a 64-bit Zobrist hash) linked to its parent's record. History is read from that chain, so ancestors are shared rather than copied.

**Why history and not just FEN.** FEN records placement, side to move, castling rights, the en passant target and the two move counters. It does not record which earlier positions occurred, and threefold repetition depends on exactly that. chess.js tracks repetitions in a per-instance map (`_positionCount`). `load()` clears that map through `clear()` (line 1827) and seeds it with only the loaded position (line 1885). Copying a state by FEN would therefore silently reset repetition counts. A search would then fail to see forced draws by repetition, or score them as wins. `status()` counts repetitions from the record chain: it compares the current position's hash with the records back to the last capture or pawn move, since no earlier position can recur. The hash includes the en passant square exactly when chess.js's does, so positions repeat exactly when they would in chess.js.

## 2. Public API

All operations are **non-mutating**. Every `ChessState` is `Object.freeze`d, and every array or object it returns is frozen.

| Member | Returns | Notes |
|---|---|---|
| `ChessState.initial()` | `ChessState` | Standard start position, empty history |
| `ChessState.fromFen(fen)` | `ChessState` | Empty history; strict validation and normalization (§5) |
| `ChessState.fromSnapshot({startFen, moves})` | `ChessState` | Replays and re-validates every move; throws `invalid-snapshot` |
| `state.play(move)` | new `ChessState` | Accepts a UCI string, `MoveSpec`, or `LegalMove`; the parent is unchanged |
| `state.legalMoves()` | `readonly LegalMove[]` | Strictly legal, sorted by `compareMoveIds`, cached |
| `state.legalMoveIds()` | `readonly MoveId[]` | Same order as `legalMoves()` |
| `state.findLegalMove(move)` | `LegalMove \| undefined` | `undefined` means well-formed but illegal |
| `state.status()` | `GameStatus` | `ongoing` / `checkmate` (with winner) / `draw` (with reasons) |
| `state.isTerminal()` | `boolean` | `status().kind !== 'ongoing'` |
| `state.sideToMove`, `state.ply`, `state.inCheck()` | | |
| `state.fen()` | `string` | **Lossy** with respect to history; never use it to copy a state |
| `state.snapshot()` / `toJSON()` | `ChessStateSnapshot` | History-preserving and JSON-safe |
| `state.describe()` | `ChessStateDescription` | Plain-data debug view for logs and future UI diagnostics |
| `state.ascii()` | `string` | Board diagram, for debugging only |

All errors are a single `ChessAdapterError` class with a `code`:

| Code | Meaning |
|---|---|
| `invalid-fen` | The FEN failed validation |
| `malformed-move` | The input is not a well-formed move identifier |
| `illegal-move` | The move is well-formed but not legal here |
| `invalid-snapshot` | The snapshot could not be replayed exactly |
| `invariant-violation` | An internal consistency check failed, which indicates a bug |

chess.js types are not re-exported.

## 3. Move representation

`MoveId` is a **branded string holding the UCI long-algebraic move**, for example `e2e4`, `e1g1`, `e5d6` or `e7e8n`.

| Move type | Encoding |
|---|---|
| Ordinary | `from` + `to` |
| Castling | The king's two-square move: `e1g1`, `e1c1`, `e8g8`, `e8c8`. This is standard (non-Chess960) UCI. The king-captures-rook spelling (`e1h1`) is not accepted; a test covers this. |
| En passant | The capturing pawn's diagonal move. `LegalMove.isEnPassant` and `captured: 'p'` describe it; the identifier carries no marker. |
| Promotion | A lowercase piece suffix, `q`, `r`, `b` or `n` (FIDE 2023 Art. 3.7.3.3). The four choices are four distinct identifiers. A promotion move without a suffix is rejected as illegal. |

**Determinism.**
- `legalMoves()` is sorted by UTF-16 code-unit comparison (`compareMoveIds`), never by `localeCompare`, because locale collation can differ between browsers and Node.
- The adapter does not rely on chess.js generation order, which the chess.js docs leave unspecified. It happens to be square-scan order from a8 (line 2374).
- Under the chosen order, promotions sort `b < n < q < r`.

**Uniqueness.** In a legal position, (from, to, promotion) identifies a legal move uniquely. `legalMoves()` asserts this and throws `invariant-violation` on a duplicate. It also asserts that every generated move belongs to the side to move.

**Parsing is strict and canonical.** `parseMoveId` rejects:
- uppercase letters, whitespace and separators;
- SAN;
- the UCI null move `0000`;
- same-square moves;
- `k` or `p` promotions;
- a promotion suffix on a move whose destination is not rank 1 or 8.

The last rule matters because chess.js's object matcher **ignores** a `promotion` field on a non-promotion move (lines 2516–2518). Left alone, it would accept `a7a8q` for a rook. `play()` therefore accepts only an identifier that is exactly in the legal set.

**Mapping to a policy index (future, Neural Network Inference).** `MoveSpec { from, to, promotion? }` carries everything that common policy encodings need:
- An 8×8×73 plane layout (AlphaZero 2017, Table S2: 56 queen-move, 8 knight-move and 9 underpromotion planes) derives the from-square, direction, distance and underpromotion piece from these fields.
- A flat move-list layout looks up the UCI string.

Some encodings flip the board for Black, and that flip depends on `sideToMove`. Which layout the network uses, whether it flips, and how it treats queen promotion are **not assumed** until the inference model is verified. The mapping will be a separate pure function `(MoveSpec, Color) → index`, tested for injectivity over all legal moves in a position set.

## 4. Branch isolation

- Each `ChessState` owns its own chess.js instance. `play()` builds the child's instance from the parent's FEN plus one move.
- Parent and children never share a mutable object. Tests check that siblings, parents and cached legal-move lists are unaffected by exploring other branches.
- `Object.freeze` turns accidental writes into `TypeError`s (ES modules are strict mode).
- `#private` fields are unaffected by freezing, which is what allows lazy caching of `legalMoves()` and `status()`.

**Cost.** `play()` copies a 64-byte board and makes one move, and legal moves are generated without SAN; chess.js writes SAN only when a move's `san` is read. A search leaf costs a few µs of rules work (`npm run bench:leaf`). `test/chess/mailbox.test.ts` checks the generator against CPW perft counts and against chess.js on random games, and `test/chess/incremental-history.test.ts` checks `ChessState` against a full chess.js replay on games full of repetitions.

## 5. FEN handling and its limits

`fromFen` adds checks that chess.js's `validateFen` (lines 1598ff) does not perform:

| Check | Why |
|---|---|
| Exactly six single-space-separated fields | chess.js's `load()` silently pads missing fields with `- - 0 1` (lines 1838–1842), which could drop castling rights |
| Castling rights need the king and rook on home squares | chess.js 1.4.0 accepts `4k3/8/8/8/8/8/8/4K3 w K - 0 1` and then **generates `e1g1` with no rook**; this was observed directly |
| The side not to move must not be in check | Such positions are unreachable, and the side to move could "capture the king" |

**Normalization.** The FEN is round-tripped through chess.js. `fen()` emits an en passant square only when an en passant capture is legal (chess.js README; implementation around line 1950). `load()`, however, puts the given en passant field into the repetition hash verbatim (line 1880). Without normalization, a start FEN like `... b KQkq e3 0 1` would never match its own later recurrences. A test shows threefold detection fails without this step and works with it. As a result, `startFen` may differ from the input in the en passant field.

**What FEN cannot carry.** Positions that occurred before `startFen` are unknown, and nothing reconstructs them. `fromFen` always yields `ply === 0` and empty history. A test shows that a FEN copy of a twice-repeated position does not reach threefold where the original would. **Callers that know the game history (the UI) must pass it through `fromSnapshot`, not via FEN.**

## 6. Terminal-state behavior

`status()` is computed once per state and cached. The checks run in this order:

1. `isCheckmate()` gives `{ kind: 'checkmate', winner }`.
2. Otherwise every applicable draw reason is collected in fixed order: `stalemate`, `insufficient-material`, `threefold-repetition`, `fifty-move-rule`.
3. No reasons gives `{ kind: 'ongoing' }`.

Two invariants are asserted and raise `invariant-violation` if broken:

- `status().kind !== 'ongoing'` exactly when chess.js `isGameOver()` is true.
- An `ongoing` position has at least one legal move, because checkmate and stalemate are read from the same legal-move list the search expands.

**Checkmate takes precedence.** A mate delivered on the 100th half-move is reported as checkmate, although chess.js `isDraw()` is also true there (test included). This is consistent with FIDE Art. 5.1.1 (checkmate "immediately ends the game") and with the checkmate-precedence clause of Art. 9.6.2.

### Draw handling: chess.js versus FIDE (Laws of Chess, effective 1 January 2023)

| Reason | chess.js 1.4.0 implementation | FIDE | Adjudication |
|---|---|---|---|
| `stalemate` | in-check false and no legal moves (line 2271) | Art. 5.2.1 | automatic |
| `insufficient-material` | K v K; K v K+B or K+N; any number of bishops all on one square color (lines 2273–2329) | Art. 5.2.2 dead position, of which chess.js detects a **subset** | automatic |
| `threefold-repetition` | Zobrist-hash count ≥ 3 (line 2331) | Art. 9.2 | **claim** by the player to move |
| `fifty-move-rule` | halfmove clock ≥ 100 (line 2334) | Art. 9.3 | **claim** |

Notes:
- chess.js ends the game at the claimable thresholds. FIDE's automatic thresholds, fivefold repetition (Art. 9.6.1) and the 75-move rule (Art. 9.6.2), are not modeled separately because the claimable ones fire first.
- Differences from the documentation:
  - The chess.js README describes `isDraw()` as covering only "50-move rule or insufficient material".
  - The installed source (lines 2336–2341) also includes **stalemate and threefold repetition**.
  - The adapter never calls `isDraw()`; it queries each predicate explicitly.
- `play()` still accepts moves in a position drawn by rule, because legal moves exist. The search must consult `status()` and not rely on move generation.
- `DRAW_REASON_FIDE` exports the article and claim-or-automatic mapping above, so Stage 2 can choose a terminal policy explicitly.

### Repetition semantics

- The chess.js hash covers piece placement, side to move, castling rights and the en passant square.
- Castling-rights sensitivity matches FIDE Art. 9.2.3.2, and a test shows identical placement with different rights does not count as a repetition.
- **Known limitation (pinned by a test).** After a double pawn push, chess.js puts the en passant square into the hash whenever an enemy pawn stands adjacent (lines 2643–2650), even if that capture is illegal (for example, the pawn is pinned). FIDE Art. 9.2.3 compares the *possible moves*, so it would treat such positions as identical to the same placement without an en passant square. chess.js can therefore **under-count** repetitions in this rare case, which delays the draw and never invents one.

## 7. Decisions affecting later search correctness

| Decision | Choice | Alternatives | Rationale |
|---|---|---|---|
| Copy semantics | Immutable states; replay from `startFen` | Mutable make/undo cursor; FEN copies | FEN copies lose repetition history; immutability rules out sibling interference. A cursor may be added later for speed and must be tested against this reference. |
| Move identity | UCI string, code-unit sorted | chess.js order; SAN; numeric index | Stable across library versions and platforms; independent of network architecture |
| Terminal predicate | Mirror chess.js `isGameOver()`, checkmate first | FIDE claim semantics; ignore draws | Matches the library exactly and is consistent with FIDE's checkmate precedence. Whether search scores claimable draws as terminal is **open for Stage 2**. |
| Invalid-FEN policy | Reject | Accept like chess.js | The search must never start from a position where generated moves are illegal |

## 8. Test coverage

Run the suite with `npm test`. It contains 6 test files under `test/chess/` with 144 tests in total.

| File | Covers | Expected values from |
|---|---|---|
| `perft.test.ts` | 7 positions: full category tallies at depths 1–3 and node counts up to depth 4 | Chess Programming Wiki *Perft Results* (third-party engines; see `test/fixtures/perft-positions.ts`) |
| `start-position.test.ts` | Initial FEN, 20 moves in exact order, successor FENs | Hand derivation from FEN rules |
| `special-moves.test.ts` | Castling (both sides, both colors, through or out of check, rights loss), en passant (capture, expiry, pinned), all 4 promotions plus capture-promotions, illegal-move rejection | Hand derivation from FIDE Arts. 3.7–3.8 |
| `terminal.test.ts` | Checkmate, stalemate, fifty-move boundaries, threefold (including move-order independence and castling-rights sensitivity), insufficient material, nonterminal positions | Hand-built positions and FIDE articles |
| `isolation-history.test.ts` | Sibling and parent isolation, freezing, snapshot and JSON round trips, FEN not reconstructing history, transpositions, FEN validation and normalization | Hand-built |
| `move-representation.test.ts` | Parsing (14 malformed forms), round trips, promotion IDs, deterministic order, conversion versus raw chess.js | Library-consistency check: this verifies conversion, *not* legality |

**Not independently validated.** `move-representation.test.ts` compares against chess.js itself, so it checks faithful conversion only. Independent evidence of correct legal-move generation comes from the CPW perft counts.

**Mutation check.** Each safeguard below was temporarily disabled, the fast suite was rerun, and the source was then restored:

| Disabled safeguard | Result |
|---|---|
| FEN normalization | Caught by 1 test |
| Checkmate-first precedence | Caught by 3 tests |
| Replay `lan` comparison | Caught by 1 test |
| Exact-identifier check in `play()` alone | **Not caught**, because the replay `lan` comparison already rejects the same inputs |
| Both promotion guards together | Caught by 2 tests |

**Known gaps:**
- The en passant hash limitation in §6 has no test.
- `play()`'s exact-identifier check is defense in depth, with no test that fails when only that check is removed.
- Dead positions beyond chess.js's patterns are not detected.
- No performance benchmark exists yet.
