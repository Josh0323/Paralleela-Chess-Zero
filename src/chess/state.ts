// A ChessState is (startFen, history), stored as a chain of position records shared with its ancestors
// History is kept, not just the FEN, because a FEN cannot recover earlier positions, so threefold repetition would be lost
// The rules run on our mailbox generator (src/chess/mailbox); chess.js validates FENs and writes SAN, and is the tests' oracle

import { Chess, validateFen } from 'chess.js';

import { ChessAdapterError } from './errors.js';
import {
  epCaptureLegal,
  inCheck,
  insufficientMaterial,
  keyFrom,
  keyPromotion,
  keyTo,
  legalMoveKeys,
  makeMove,
  moveKey,
} from './mailbox/movegen.js';
import { BLACK, KING, PAWN, positionFromFen, positionToFen, squareName, type Position } from './mailbox/position.js';
import { formatMoveId, toMoveId, type LegalMove, type MoveId, type MoveSpec } from './move.js';
import { opponent, type Color, type PieceType, type PromotionPiece, type Square } from './types.js';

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
  readonly position: Position;
  readonly ply: number;
  /** Filled on first use */
  fen: string | undefined;
}

// Positions are never written after creation, so sibling branches cannot observe each other's moves
export class ChessState {
  /** Normalized by fromFen */
  readonly startFen: string;

  // Private fields are unaffected by Object.freeze, which allows lazy caches on a frozen instance
  readonly #record: PositionRecord;
  #history: readonly MoveId[] | undefined;
  #keys: readonly number[] | undefined;
  #keyById: ReadonlyMap<MoveId, number> | undefined;
  #legalIds: readonly MoveId[] | undefined;
  #legalMoves: readonly LegalMove[] | undefined;
  #legalById: ReadonlyMap<MoveId, LegalMove> | undefined;
  #sans: ReadonlyMap<string, string> | undefined;
  #status: GameStatus | undefined;

  private constructor(startFen: string, record: PositionRecord) {
    this.startFen = startFen;
    this.#record = record;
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
    return new ChessState(canonical, rootRecord(canonical));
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
      let state = new ChessState(startFen, rootRecord(startFen));
      for (const move of snapshot.moves) state = state.play(toMoveId(move));
      return state;
    } catch (error) {
      if (error instanceof ChessAdapterError && error.code !== 'invariant-violation') {
        throw new ChessAdapterError('invalid-snapshot', `Snapshot could not be replayed: ${error.message}`, { cause: error });
      }
      throw error;
    }
  }

  get sideToMove(): Color {
    return this.#record.position.turn === BLACK ? 'b' : 'w';
  }

  get ply(): number {
    return this.#record.ply;
  }

  // Lossy: it has no repetition history, so never copy a state through it
  fen(): string {
    return fenOf(this.#record);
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
      fens.push(fenOf(record));
    }
    return Object.freeze(fens.reverse());
  }

  inCheck(): boolean {
    return inCheck(this.#record.position);
  }

  // Sorted by compareMoveIds, because move keys ascend in MoveId order
  legalMoves(): readonly LegalMove[] {
    if (this.#legalMoves === undefined) {
      const position = this.#record.position;
      const color = this.sideToMove;
      const san = (id: MoveId): string => this.#san(id);
      this.#legalMoves = Object.freeze(this.#legalKeys().map((key) => legalMove(position, key, color, san)));
    }
    return this.#legalMoves;
  }

  legalMoveIds(): readonly MoveId[] {
    if (this.#legalIds === undefined) this.#legalIds = Object.freeze(this.#legalKeys().map(moveIdOf));
    return this.#legalIds;
  }

  // undefined when the move is well-formed but illegal here
  findLegalMove(move: string | MoveSpec): LegalMove | undefined {
    if (this.#legalById === undefined) this.#legalById = new Map(this.legalMoves().map((legal) => [legal.id, legal]));
    return this.#legalById.get(toMoveId(move));
  }

  // The exact identifier must be legal, so a promotion suffix on a non-promotion move is rejected
  // Moves are still accepted after a draw by rule, so callers must check status() themselves
  play(move: string | MoveSpec): ChessState {
    const id = toMoveId(move);
    if (this.#keyById === undefined) {
      const keys = this.#legalKeys();
      this.#keyById = new Map(this.legalMoveIds().map((legal, i) => [legal, keys[i]!]));
    }
    const key = this.#keyById.get(id);
    if (key === undefined) {
      throw new ChessAdapterError('illegal-move', `Illegal move ${id} in position ${this.fen()}`);
    }
    const parent = this.#record;
    return new ChessState(this.startFen, { parent, move: id, position: makeMove(parent.position, key), ply: parent.ply + 1, fen: undefined });
  }

  // Checkmate is tested first, so a mating move that also reaches 100 half-moves is a checkmate, as in FIDE, not a draw
  status(): GameStatus {
    if (this.#status === undefined) {
      const position = this.#record.position;
      const stuck = this.#legalKeys().length === 0;
      const check = inCheck(position);
      if (stuck && check) {
        this.#status = Object.freeze({ kind: 'checkmate', winner: opponent(this.sideToMove) });
      } else {
        const reasons: DrawReason[] = [];
        if (stuck) reasons.push('stalemate');
        if (insufficientMaterial(position)) reasons.push('insufficient-material');
        if (isThreefold(this.#record)) reasons.push('threefold-repetition');
        if (position.halfmoves >= 100) reasons.push('fifty-move-rule');
        this.#status =
          reasons.length > 0 ? Object.freeze({ kind: 'draw', reasons: Object.freeze(reasons) }) : Object.freeze({ kind: 'ongoing' });
      }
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

  #legalKeys(): readonly number[] {
    if (this.#keys === undefined) this.#keys = legalMoveKeys(this.#record.position);
    return this.#keys;
  }

  // SAN is only for display, so chess.js writes it, once per position and only when asked
  #san(id: MoveId): string {
    if (this.#sans === undefined) {
      this.#sans = new Map(new Chess(this.fen()).moves({ verbose: true }).map((move) => [move.lan, move.san]));
    }
    const san = this.#sans.get(id);
    if (san === undefined) throw invariant(`chess.js has no SAN for ${id} in ${this.fen()}`);
    return san;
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

function rootRecord(fen: string): PositionRecord {
  return { parent: null, move: null, position: positionFromFen(fen), ply: 0, fen };
}

function fenOf(record: PositionRecord): string {
  record.fen ??= positionToFen(record.position, epCaptureLegal(record.position));
  return record.fen;
}

// Only positions since the last capture or pawn move are compared, since no earlier position can recur
function isThreefold(record: PositionRecord): boolean {
  const { hashLo, hashHi, halfmoves } = record.position;
  let count = 1;
  let earlier = record.parent;
  for (let back = 1; earlier !== null && back <= halfmoves; back++, earlier = earlier.parent) {
    if (earlier.position.hashLo === hashLo && earlier.position.hashHi === hashHi && ++count === 3) return true;
  }
  return false;
}

const PIECE_TYPES: readonly PieceType[] = ['p', 'n', 'b', 'r', 'q', 'k'];
const moveIds: MoveId[] = [];

export function moveIdOf(key: number): MoveId {
  const promotion = keyPromotion(key);
  const spec = { from: squareName(keyFrom(key)) as Square, to: squareName(keyTo(key)) as Square };
  moveIds[key] ??= formatMoveId(promotion === 0 ? spec : { ...spec, promotion: PIECE_TYPES[promotion - 1] as PromotionPiece });
  return moveIds[key];
}

const PROMOTION_KINDS: Readonly<Record<string, number>> = { n: 2, b: 3, r: 4, q: 5 };
const squareIndex = (name: string): number => (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);

export function moveKeyOf(id: MoveId): number {
  return moveKey(squareIndex(id.slice(0, 2)), squareIndex(id.slice(2, 4)), PROMOTION_KINDS[id.charAt(4)] ?? 0);
}

function legalMove(position: Position, key: number, color: Color, san: (id: MoveId) => string): LegalMove {
  const id = moveIdOf(key);
  const from = keyFrom(key);
  const to = keyTo(key);
  const promotion = keyPromotion(key);
  const piece = position.board[from]! & 7;
  const target = position.board[to]!;
  const isEnPassant = piece === PAWN && to === position.ep && target === 0 && (from & 7) !== (to & 7);
  const captured = isEnPassant ? 'p' : target === 0 ? undefined : PIECE_TYPES[(target & 7) - 1]!;
  const castling = piece === KING && to - from === 2 ? 'kingside' : piece === KING && from - to === 2 ? 'queenside' : null;
  const move = {
    from: squareName(from) as Square,
    to: squareName(to) as Square,
    ...(promotion === 0 ? {} : { promotion: PIECE_TYPES[promotion - 1] as PromotionPiece }),
    id,
    color,
    piece: PIECE_TYPES[piece - 1]!,
    get san(): string {
      return san(id);
    },
    isCapture: captured !== undefined,
    isEnPassant,
    castling,
    isDoublePawnPush: piece === PAWN && Math.abs(to - from) === 16,
    ...(captured === undefined ? {} : { captured }),
  } as const;
  return Object.freeze(move);
}

function invariant(message: string): ChessAdapterError {
  return new ChessAdapterError('invariant-violation', message);
}
