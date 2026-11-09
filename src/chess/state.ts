/**
 * Immutable chess state built on chess.js 1.4.0
 *
 * A ChessState is the pair (startFen, history), where history is the list of moves played from startFen
 * The current position is derived by replaying history on a private chess.js instance
 * Every operation is non-mutating and play() returns a new ChessState
 *
 * The state stores history rather than only the current FEN for a correctness reason
 * FEN encodes placement, side to move, castling rights, en passant target, and move counters
 * FEN does not encode which earlier positions occurred, so threefold repetition cannot be recovered from FEN alone
 * Copying a state by FEN would silently reset repetition counts and could make the search miss forced draws
 */

import { Chess, validateFen, type Move as ChessJsMove } from 'chess.js';

import { ChessAdapterError } from './errors.js';
import {
  compareMoveIds,
  formatMoveId,
  parseMoveId,
  toMoveId,
  type LegalMove,
  type MoveId,
  type MoveSpec,
} from './move.js';
import { isPromotionPiece, isSquare, opponent, type Color, type PieceType, type Square } from './types.js';

/** FEN of the standard initial position */
export const STANDARD_START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

/**
 * Reasons chess.js 1.4.0 reports a position as drawn
 *
 * Several reasons can hold at once, for example stalemate on a repeated position
 * Dead positions beyond chess.js's insufficient-material patterns are not detected
 */
export type DrawReason = 'stalemate' | 'insufficient-material' | 'threefold-repetition' | 'fifty-move-rule';

/**
 * Terminal classification of a position
 *
 * kind is 'ongoing' exactly when chess.js isGameOver() is false, which the adapter asserts
 * A checkmate is reported as checkmate even if a draw-by-rule condition also holds
 */
export type GameStatus =
  | { readonly kind: 'ongoing' }
  | { readonly kind: 'checkmate'; readonly winner: Color }
  | { readonly kind: 'draw'; readonly reasons: readonly DrawReason[] };

/**
 * How each chess.js draw reason relates to the FIDE Laws of Chess (effective 1 January 2023)
 *
 * chess.js treats every listed reason as an immediate game end
 * Under FIDE, threefold repetition (Article 9.2) and the fifty-move rule (Article 9.3) require a claim by the player to move
 * FIDE's automatic counterparts are fivefold repetition (Article 9.6.1) and the 75-move rule (Article 9.6.2), which chess.js does not model separately
 * Whether the search should treat claimable draws as terminal is a Stage 2 decision documented in docs/CHESS_ADAPTER.md
 */
export const DRAW_REASON_FIDE: Readonly<
  Record<DrawReason, { readonly article: string; readonly adjudication: 'automatic' | 'claim' }>
> = Object.freeze({
  stalemate: Object.freeze({ article: '5.2.1', adjudication: 'automatic' }),
  // chess.js detects only a subset of FIDE dead positions: K v K, K v K plus one minor piece, and kings with only bishops all on one square color
  'insufficient-material': Object.freeze({ article: '5.2.2', adjudication: 'automatic' }),
  'threefold-repetition': Object.freeze({ article: '9.2', adjudication: 'claim' }),
  'fifty-move-rule': Object.freeze({ article: '9.3', adjudication: 'claim' }),
});

/**
 * JSON-safe serialization that preserves repetition-relevant history
 *
 * Replaying moves from startFen reproduces the exact state, including repetition counts accumulated since startFen
 * Positions that occurred before startFen are unknown, and no serialization can recover them
 */
export interface ChessStateSnapshot {
  readonly startFen: string;
  readonly moves: readonly string[];
}

/** Plain-data inspection view for debugging, logging, and future UI diagnostics */
export interface ChessStateDescription {
  readonly fen: string;
  readonly startFen: string;
  readonly sideToMove: Color;
  readonly ply: number;
  readonly history: readonly MoveId[];
  readonly inCheck: boolean;
  readonly status: GameStatus;
  readonly legalMoves: readonly MoveId[];
}

/**
 * Immutable chess position with the move history needed for repetition-sensitive rules
 *
 * Mutation: no public method mutates a ChessState, and every instance is frozen
 * Isolation: each instance owns a private chess.js object that is never exposed or shared
 * Sibling branches created by play() therefore cannot observe each other's moves
 * Cost: play() replays the full history from startFen because chess.js 1.4.0 has no public clone operation
 * The replay cost is linear in game length, which is acceptable for a correctness baseline
 */
export class ChessState {
  /** Canonical FEN the history is replayed from, as normalized by fromFen */
  readonly startFen: string;

  // ECMAScript private fields are unaffected by Object.freeze, which allows lazy caches on a frozen instance
  // They are also invisible to callers at runtime, unlike TypeScript private members
  readonly #history: readonly MoveId[];
  readonly #game: Chess;
  #legalMoves: readonly LegalMove[] | undefined;
  #legalById: ReadonlyMap<MoveId, LegalMove> | undefined;
  #status: GameStatus | undefined;

  private constructor(startFen: string, history: readonly MoveId[], game: Chess) {
    this.startFen = startFen;
    this.#history = history;
    this.#game = game;
    Object.freeze(this);
  }

  /** Creates the standard initial position with empty history */
  static initial(): ChessState {
    return ChessState.fromFen(STANDARD_START_FEN);
  }

  /**
   * Creates a state from a FEN with empty history
   *
   * The FEN must have all six fields because chess.js would otherwise silently default missing castling, en passant, and counter fields
   * Beyond chess.js validateFen, this also rejects castling rights without the king and rook on their home squares
   * chess.js 1.4.0 accepts such FENs and then generates castling moves without a rook
   * It also rejects positions where the side not to move is in check, since such positions cannot arise legally
   * The FEN is normalized through chess.js so an en passant target with no legal capture is dropped
   * Normalizing matters because chess.js includes the en passant square in its repetition hash
   * An unusable target in the start FEN would otherwise make the start position look different from later identical positions
   *
   * @param fen - Six-field FEN string
   * @returns A state whose history starts at this position
   * @throws ChessAdapterError with code 'invalid-fen' when validation fails
   */
  static fromFen(fen: string): ChessState {
    const canonical = validateAndNormalizeFen(fen);
    return new ChessState(canonical, Object.freeze([]), new Chess(canonical));
  }

  /**
   * Reconstructs a state by replaying a snapshot's moves from its start FEN
   *
   * Every move is checked for legality during replay, so a corrupted snapshot cannot produce an inconsistent state
   *
   * @param snapshot - Value produced by snapshot() or JSON.parse of it
   * @returns The reconstructed state
   * @throws ChessAdapterError with code 'invalid-snapshot' when the shape, start FEN, or any move is invalid
   */
  static fromSnapshot(snapshot: ChessStateSnapshot): ChessState {
    const raw: unknown = snapshot;
    if (
      typeof raw !== 'object' ||
      raw === null ||
      typeof (raw as { startFen?: unknown }).startFen !== 'string' ||
      !Array.isArray((raw as { moves?: unknown }).moves)
    ) {
      throw new ChessAdapterError('invalid-snapshot', 'Snapshot must be an object with a string startFen and a moves array');
    }
    try {
      const startFen = validateAndNormalizeFen(snapshot.startFen);
      const history = Object.freeze(snapshot.moves.map((move) => toMoveId(move)));
      return new ChessState(startFen, history, replay(startFen, history));
    } catch (error) {
      if (error instanceof ChessAdapterError && error.code !== 'invariant-violation') {
        throw new ChessAdapterError('invalid-snapshot', `Snapshot could not be replayed: ${error.message}`, { cause: error });
      }
      throw error;
    }
  }

  /** Color of the side to move */
  get sideToMove(): Color {
    return this.#game.turn();
  }

  /** Number of half-moves played since startFen */
  get ply(): number {
    return this.#history.length;
  }

  /**
   * Current position as FEN
   *
   * This is lossy with respect to repetition history and must not be used to copy a state
   * chess.js emits the en passant square only when an en passant capture is legal, so the output can differ from the input FEN
   */
  fen(): string {
    return this.#game.fen();
  }

  /** Moves played since startFen, as a frozen array */
  history(): readonly MoveId[] {
    return this.#history;
  }

  /** True when the side to move is in check */
  inCheck(): boolean {
    return this.#game.inCheck();
  }

  /**
   * Legal moves for the side to move, sorted by compareMoveIds
   *
   * chess.js generates strictly legal moves, so moves leaving the mover's king in check are excluded
   * The order is deterministic and independent of chess.js's undocumented generation order
   * The result is cached because the state is immutable
   *
   * @returns Frozen array of frozen LegalMove objects
   * @throws ChessAdapterError with code 'invariant-violation' if chess.js output breaks an adapter assumption
   */
  legalMoves(): readonly LegalMove[] {
    if (this.#legalMoves === undefined) {
      const turn = this.#game.turn();
      const moves = this.#game.moves({ verbose: true }).map(toLegalMove);
      moves.sort((a, b) => compareMoveIds(a.id, b.id));
      for (let i = 0; i < moves.length; i++) {
        const move = moves[i]!;
        // A move attributed to the wrong color would mean the position or turn was corrupted
        if (move.color !== turn) {
          throw invariant(`Generated move ${move.id} for ${move.color} while ${turn} is to move`);
        }
        // Duplicate identifiers would merge two distinct moves into one search edge
        if (i > 0 && moves[i - 1]!.id === move.id) {
          throw invariant(`Duplicate move identifier ${move.id} in position ${this.fen()}`);
        }
      }
      this.#legalMoves = Object.freeze(moves);
    }
    return this.#legalMoves;
  }

  /** Identifiers of legalMoves() in the same deterministic order */
  legalMoveIds(): readonly MoveId[] {
    return Object.freeze(this.legalMoves().map((move) => move.id));
  }

  /**
   * Looks up a legal move by identifier or description
   *
   * @param move - UCI string, MoveSpec, or LegalMove
   * @returns The matching LegalMove, or undefined when the move is well-formed but illegal here
   * @throws ChessAdapterError with code 'malformed-move' when the input is structurally invalid
   */
  findLegalMove(move: string | MoveSpec): LegalMove | undefined {
    return this.#legalMap().get(toMoveId(move));
  }

  /**
   * Returns the successor state after a legal move, leaving this state unchanged
   *
   * Legality is checked against this state's exact identifier set before chess.js is involved
   * This guards against chess.js object-move matching, which ignores a promotion field on non-promotion moves
   * Moves are still accepted after a draw by rule because legal moves exist, so callers must check status() themselves
   *
   * @param move - UCI string, MoveSpec, or LegalMove
   * @returns A new ChessState with the move appended to history
   * @throws ChessAdapterError with code 'malformed-move' for structurally invalid input
   * @throws ChessAdapterError with code 'illegal-move' when the move is not legal in this position
   */
  play(move: string | MoveSpec): ChessState {
    const id = toMoveId(move);
    if (!this.#legalMap().has(id)) {
      throw new ChessAdapterError('illegal-move', `Illegal move ${id} in position ${this.fen()}`);
    }
    const history = Object.freeze([...this.#history, id]);
    return new ChessState(this.startFen, history, replay(this.startFen, history));
  }

  /**
   * Terminal classification of the current position
   *
   * Checkmate is tested first so a mating move that also completes 100 half-moves is classified as checkmate
   * This matches FIDE Article 5.1.1, where checkmate immediately ends the game
   * It is also consistent with the checkmate-precedence clause FIDE attaches to the 75-move rule in Article 9.6.2
   * chess.js isDraw() alone would report that position as drawn
   * Draw reasons are listed in the fixed order of DrawReason so the result is deterministic
   *
   * @throws ChessAdapterError with code 'invariant-violation' if the classification disagrees with chess.js isGameOver()
   */
  status(): GameStatus {
    if (this.#status === undefined) {
      const game = this.#game;
      let status: GameStatus;
      if (game.isCheckmate()) {
        status = Object.freeze({ kind: 'checkmate', winner: opponent(game.turn()) });
      } else {
        const reasons: DrawReason[] = [];
        if (game.isStalemate()) reasons.push('stalemate');
        if (game.isInsufficientMaterial()) reasons.push('insufficient-material');
        if (game.isThreefoldRepetition()) reasons.push('threefold-repetition');
        if (game.isDrawByFiftyMoves()) reasons.push('fifty-move-rule');
        status =
          reasons.length > 0
            ? Object.freeze({ kind: 'draw', reasons: Object.freeze(reasons) })
            : Object.freeze({ kind: 'ongoing' });
      }
      // The search will rely on exactly one terminal predicate, so disagreement with chess.js must fail loudly
      if ((status.kind !== 'ongoing') !== game.isGameOver()) {
        throw invariant(`Status ${status.kind} disagrees with chess.js isGameOver() in ${this.fen()}`);
      }
      // A nonterminal position without legal moves would leave the search with no edge to expand
      // perft(1) counts strictly legal moves without building verbose Move objects, which keeps this check cheap
      // Verbose generation computes SAN and an after-FEN per move and costs several times more
      // In chess.js 1.4.0 perft uses _makeMove and _undoMove, which never touch the repetition counts
      // Only the public undo() decrements those counts, so this check cannot corrupt threefold detection
      if (status.kind === 'ongoing' && game.perft(1) === 0) {
        throw invariant(`Ongoing position has no legal moves: ${this.fen()}`);
      }
      this.#status = status;
    }
    return this.#status;
  }

  /** True when status() is not 'ongoing' */
  isTerminal(): boolean {
    return this.status().kind !== 'ongoing';
  }

  /**
   * History-preserving serialization
   *
   * ChessState.fromSnapshot(state.snapshot()) reproduces the same position, history, and repetition behavior
   */
  snapshot(): ChessStateSnapshot {
    return Object.freeze({ startFen: this.startFen, moves: Object.freeze([...this.#history]) });
  }

  /** JSON.stringify uses the history-preserving snapshot rather than the lossy FEN */
  toJSON(): ChessStateSnapshot {
    return this.snapshot();
  }

  /** Plain-data view of the state for debugging and diagnostics */
  describe(): ChessStateDescription {
    return Object.freeze({
      fen: this.fen(),
      startFen: this.startFen,
      sideToMove: this.sideToMove,
      ply: this.ply,
      history: this.#history,
      inCheck: this.inCheck(),
      status: this.status(),
      legalMoves: this.legalMoveIds(),
    });
  }

  /** Text diagram of the board from chess.js, intended only for debugging */
  ascii(): string {
    return this.#game.ascii();
  }

  #legalMap(): ReadonlyMap<MoveId, LegalMove> {
    if (this.#legalById === undefined) {
      this.#legalById = new Map(this.legalMoves().map((move) => [move.id, move]));
    }
    return this.#legalById;
  }
}

const CASTLING_REQUIREMENTS: Readonly<Record<string, { color: Color; king: Square; rook: Square }>> = {
  K: { color: 'w', king: 'e1', rook: 'h1' },
  Q: { color: 'w', king: 'e1', rook: 'a1' },
  k: { color: 'b', king: 'e8', rook: 'h8' },
  q: { color: 'b', king: 'e8', rook: 'a8' },
};

function validateAndNormalizeFen(fen: string): string {
  if (typeof fen !== 'string') {
    throw new ChessAdapterError('invalid-fen', `FEN must be a string, received ${typeof fen}`);
  }
  // Requiring single spaces and six fields prevents chess.js from padding omitted fields with defaults
  const fields = fen.split(' ');
  if (fields.length !== 6 || fields.some((field) => field.length === 0)) {
    throw new ChessAdapterError('invalid-fen', `FEN must have exactly six single-space-separated fields: ${JSON.stringify(fen)}`);
  }
  const verdict = validateFen(fen);
  if (!verdict.ok) {
    throw new ChessAdapterError('invalid-fen', `${verdict.error ?? 'Invalid FEN'}: ${fen}`);
  }
  const game = new Chess(fen);

  const castling = fields[2]!;
  if (castling !== '-') {
    for (const right of castling) {
      const requirement = CASTLING_REQUIREMENTS[right];
      const king = requirement === undefined ? undefined : game.get(requirement.king);
      const rook = requirement === undefined ? undefined : game.get(requirement.rook);
      if (
        requirement === undefined ||
        king?.type !== 'k' ||
        king.color !== requirement.color ||
        rook?.type !== 'r' ||
        rook.color !== requirement.color
      ) {
        throw new ChessAdapterError('invalid-fen', `Castling right '${right}' requires king and rook on home squares: ${fen}`);
      }
    }
  }

  const mover = game.turn();
  const waitingKing = game.findPiece({ type: 'k', color: opponent(mover) })[0];
  if (waitingKing === undefined || game.isAttacked(waitingKing, mover)) {
    throw new ChessAdapterError('invalid-fen', `Side not to move is in check, so the position is unreachable: ${fen}`);
  }

  return game.fen();
}

/**
 * Rebuilds a chess.js instance from startFen and a move list
 *
 * Each move is applied through chess.js and the move it actually played is compared with the requested identifier
 * The comparison detects any case where chess.js matched a different move than requested
 */
function replay(startFen: string, history: readonly MoveId[]): Chess {
  const game = new Chess(startFen);
  for (const id of history) {
    const spec = parseMoveId(id);
    let played: ChessJsMove;
    try {
      played = game.move(
        spec.promotion === undefined
          ? { from: spec.from, to: spec.to }
          : { from: spec.from, to: spec.to, promotion: spec.promotion },
      );
    } catch (error) {
      throw new ChessAdapterError('illegal-move', `Illegal move ${id} during replay at ${game.fen()}`, { cause: error });
    }
    if (played.lan !== id) {
      throw new ChessAdapterError('illegal-move', `chess.js played ${played.lan} when ${id} was requested at ${played.before}`);
    }
  }
  return game;
}

function toLegalMove(move: ChessJsMove): LegalMove {
  if (!isSquare(move.from) || !isSquare(move.to)) {
    throw invariant(`chess.js produced a move with invalid squares: ${move.lan}`);
  }
  if (move.promotion !== undefined && !isPromotionPiece(move.promotion)) {
    throw invariant(`chess.js produced an invalid promotion piece: ${move.lan}`);
  }
  const spec: MoveSpec =
    move.promotion === undefined
      ? { from: move.from, to: move.to }
      : { from: move.from, to: move.to, promotion: move.promotion };
  const id = formatMoveId(spec);
  // Our identifier must equal chess.js's own long-algebraic field, otherwise replay could not round-trip
  if (id !== move.lan) {
    throw invariant(`Identifier ${id} differs from chess.js lan ${move.lan}`);
  }
  const castling = move.isKingsideCastle() ? 'kingside' : move.isQueensideCastle() ? 'queenside' : null;
  const base = {
    ...spec,
    id,
    color: move.color,
    piece: move.piece as PieceType,
    san: move.san,
    // chess.js isCapture() is false for en passant, so capture status is derived from the captured piece instead
    isCapture: move.captured !== undefined,
    isEnPassant: move.isEnPassant(),
    castling,
    isDoublePawnPush: move.isBigPawn(),
  } as const;
  return Object.freeze(move.captured === undefined ? base : { ...base, captured: move.captured as PieceType });
}

function invariant(message: string): ChessAdapterError {
  return new ChessAdapterError('invariant-violation', message);
}
