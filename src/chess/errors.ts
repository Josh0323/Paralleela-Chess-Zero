/**
 * Error codes let callers distinguish bad input from engine bugs without parsing messages
 *
 * 'invalid-fen' means the FEN failed syntax or legality validation
 * 'malformed-move' means the move text or object is not a well-formed move identifier
 * 'illegal-move' means the move is well-formed but not legal in the current position
 * 'invalid-snapshot' means a serialized state could not be replayed exactly
 * 'invariant-violation' means the adapter detected an internal inconsistency and indicates a bug
 */
export type ChessAdapterErrorCode =
  | 'invalid-fen'
  | 'malformed-move'
  | 'illegal-move'
  | 'invalid-snapshot'
  | 'invariant-violation';

/** The single error type thrown by the chess adapter */
export class ChessAdapterError extends Error {
  readonly code: ChessAdapterErrorCode;

  constructor(code: ChessAdapterErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'ChessAdapterError';
    this.code = code;
  }
}
