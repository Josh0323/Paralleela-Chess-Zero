// A ChessState is (startFen, history), stored as a chain of position records shared with its ancestors
// History is kept, not just the FEN, because a FEN cannot recover earlier positions, so threefold repetition would be lost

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

export const STANDARD_START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

// Several reasons can hold at once; dead positions beyond chess.js's insufficient-material patterns are not detected
export type DrawReason = 'stalemate' | 'insufficient-material' | 'threefold-repetition' | 'fifty-move-rule';

// Checkmate wins over a draw-by-rule condition that also holds
export type GameStatus =
  | { readonly kind: 'ongoing' }
  | { readonly kind: 'checkmate'; readonly winner: Color }
  | { readonly kind: 'draw'; readonly reasons: readonly DrawReason[] };

// Replaying moves from startFen reproduces repetition counts since startFen; positions before it are unknown
export interface ChessStateSnapshot {
  readonly startFen: string;
  readonly moves: readonly string[];
}

interface PositionRecord {
  readonly parent: PositionRecord | null;
  /** The move that led here, null at startFen */
  readonly move: MoveId | null;
  readonly fen: string;
  // chess.js's own Zobrist hash, so repetitions are counted exactly as chess.js counts them
  readonly hash: string;
  readonly halfmoves: number;
  readonly ply: number;
}

// Each instance owns its chess.js object, so sibling branches cannot observe each other's moves
export class ChessState {
  /** Normalized by fromFen */
  readonly startFen: string;

  // Private fields are unaffected by Object.freeze, which allows lazy caches on a frozen instance
  readonly #record: PositionRecord;
  readonly #game: Chess;
  #history: readonly MoveId[] | undefined;
  #legalMoves: readonly LegalMove[] | undefined;
  #legalById: ReadonlyMap<MoveId, LegalMove> | undefined;
  #status: GameStatus | undefined;

  private constructor(startFen: string, record: PositionRecord, game: Chess) {
    this.startFen = startFen;
    this.#record = record;
    this.#game = game;
    Object.freeze(this);
  }

  static initial(): ChessState {
    return ChessState.fromFen(STANDARD_START_FEN);
  }

  // Stricter than chess.js validateFen: six fields, castling rights only with king and rook at home, side not to move not in check
  // Normalizing through chess.js drops an en passant square no pawn can capture; chess.js hashes that square for repetition,
  // so keeping it would make the start position look different from later identical positions
  static fromFen(fen: string): ChessState {
    const canonical = validateAndNormalizeFen(fen);
    const game = new Chess(canonical);
    return new ChessState(canonical, positionRecord(null, null, game), game);
  }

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
      const history = snapshot.moves.map((move) => toMoveId(move));
      const game = new Chess(startFen);
      let record = positionRecord(null, null, game);
      for (const id of history) {
        playOn(game, id);
        record = positionRecord(record, id, game);
      }
      return new ChessState(startFen, record, game);
    } catch (error) {
      if (error instanceof ChessAdapterError && error.code !== 'invariant-violation') {
        throw new ChessAdapterError('invalid-snapshot', `Snapshot could not be replayed: ${error.message}`, { cause: error });
      }
      throw error;
    }
  }

  get sideToMove(): Color {
    return this.#game.turn();
  }

  get ply(): number {
    return this.#record.ply;
  }

  // Lossy: it has no repetition history, so never copy a state through it
  fen(): string {
    return this.#record.fen;
  }

  history(): readonly MoveId[] {
    if (this.#history === undefined) {
      const moves: MoveId[] = new Array<MoveId>(this.#record.ply);
      for (let record = this.#record; record.move !== null; record = record.parent!) moves[record.ply - 1] = record.move;
      this.#history = Object.freeze(moves);
    }
    return this.#history;
  }

  /** FENs of the last count positions, oldest first; fewer when the game since startFen is shorter */
  recentFens(count: number): readonly string[] {
    const fens: string[] = [];
    for (let record: PositionRecord | null = this.#record; record !== null && fens.length < count; record = record.parent) {
      fens.push(record.fen);
    }
    return Object.freeze(fens.reverse());
  }

  inCheck(): boolean {
    return this.#game.inCheck();
  }

  // Sorted by compareMoveIds, so the order never depends on chess.js's generation order
  legalMoves(): readonly LegalMove[] {
    if (this.#legalMoves === undefined) {
      const turn = this.#game.turn();
      const moves = this.#game.moves({ verbose: true }).map(toLegalMove);
      moves.sort((a, b) => compareMoveIds(a.id, b.id));
      for (let i = 0; i < moves.length; i++) {
        const move = moves[i]!;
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

  legalMoveIds(): readonly MoveId[] {
    return Object.freeze(this.legalMoves().map((move) => move.id));
  }

  // undefined when the move is well-formed but illegal here
  findLegalMove(move: string | MoveSpec): LegalMove | undefined {
    return this.#legalMap().get(toMoveId(move));
  }

  // Checks our own legal set first, because chess.js object-move matching ignores a promotion field on non-promotion moves
  // Moves are still accepted after a draw by rule, so callers must check status() themselves
  play(move: string | MoveSpec): ChessState {
    const id = toMoveId(move);
    if (!this.#legalMap().has(id)) {
      throw new ChessAdapterError('illegal-move', `Illegal move ${id} in position ${this.fen()}`);
    }
    // A fresh chess.js loaded from a FEN has no repetition counts, so status() counts repetitions from the records
    const game = new Chess(this.#record.fen, { skipValidation: true });
    playOn(game, id);
    return new ChessState(this.startFen, positionRecord(this.#record, id, game), game);
  }

  // Checkmate is tested first, so a mating move that also reaches 100 half-moves is a checkmate, as in FIDE, not a draw
  status(): GameStatus {
    if (this.#status === undefined) {
      const game = this.#game;
      const repeated = isThreefold(this.#record);
      let status: GameStatus;
      if (game.isCheckmate()) {
        status = Object.freeze({ kind: 'checkmate', winner: opponent(game.turn()) });
      } else {
        const reasons: DrawReason[] = [];
        if (game.isStalemate()) reasons.push('stalemate');
        if (game.isInsufficientMaterial()) reasons.push('insufficient-material');
        if (repeated) reasons.push('threefold-repetition');
        if (game.isDrawByFiftyMoves()) reasons.push('fifty-move-rule');
        status =
          reasons.length > 0
            ? Object.freeze({ kind: 'draw', reasons: Object.freeze(reasons) })
            : Object.freeze({ kind: 'ongoing' });
      }
      // The search relies on exactly one terminal predicate, so disagreement with chess.js must fail loudly
      // chess.js only sees repetitions when it replayed the game itself (fromSnapshot), so ours are added to its verdict
      if ((status.kind !== 'ongoing') !== (game.isGameOver() || repeated)) {
        throw invariant(`Status ${status.kind} disagrees with chess.js isGameOver() in ${this.fen()}`);
      }
      if (game.isThreefoldRepetition() && !repeated) {
        throw invariant(`chess.js sees a threefold repetition that the position records miss in ${this.fen()}`);
      }
      // perft(1) counts legal moves cheaply, and in chess.js 1.4.0 it never touches the repetition counts
      if (status.kind === 'ongoing' && game.perft(1) === 0) {
        throw invariant(`Ongoing position has no legal moves: ${this.fen()}`);
      }
      this.#status = status;
    }
    return this.#status;
  }

  isTerminal(): boolean {
    return this.status().kind !== 'ongoing';
  }

  snapshot(): ChessStateSnapshot {
    return Object.freeze({ startFen: this.startFen, moves: Object.freeze([...this.history()]) });
  }

  // JSON.stringify uses the history-preserving snapshot rather than the lossy FEN
  toJSON(): ChessStateSnapshot {
    return this.snapshot();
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

  // chess.js accepts castling rights without the rook and then generates castling moves without one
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

// Compares the move chess.js actually played with the requested one, to catch it matching a different move
function playOn(game: Chess, id: MoveId): void {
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

function positionRecord(parent: PositionRecord | null, move: MoveId | null, game: Chess): PositionRecord {
  const fen = game.fen();
  return {
    parent,
    move,
    fen,
    hash: game.hash(),
    halfmoves: Number(fen.split(' ')[4]),
    ply: parent === null ? 0 : parent.ply + 1,
  };
}

// Only positions since the last capture or pawn move are compared, since no earlier position can recur
function isThreefold(record: PositionRecord): boolean {
  let count = 1;
  let earlier = record.parent;
  for (let back = 1; earlier !== null && back <= record.halfmoves; back++, earlier = earlier.parent) {
    if (earlier.hash === record.hash && ++count === 3) return true;
  }
  return false;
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
