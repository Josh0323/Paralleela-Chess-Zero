// Public surface of the chess-rules layer
// chess.js types are intentionally not re-exported so callers cannot couple to the library
export { ChessAdapterError, type ChessAdapterErrorCode } from './errors.js';
export {
  compareMoveIds,
  formatMoveId,
  parseMoveId,
  toMoveId,
  type CastlingSide,
  type LegalMove,
  type MoveId,
  type MoveSpec,
} from './move.js';
export {
  ChessState,
  DRAW_REASON_FIDE,
  STANDARD_START_FEN,
  type ChessStateDescription,
  type ChessStateSnapshot,
  type DrawReason,
  type GameStatus,
} from './state.js';
export {
  isPromotionPiece,
  isSquare,
  opponent,
  type Color,
  type File,
  type PieceType,
  type PromotionPiece,
  type Rank,
  type Square,
} from './types.js';
