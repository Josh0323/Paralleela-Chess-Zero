export type ChessAdapterErrorCode =
  | 'invalid-fen'
  | 'malformed-move'
  | 'illegal-move'
  | 'invalid-snapshot'
  | 'invariant-violation';

export class ChessAdapterError extends Error {
  readonly code: ChessAdapterErrorCode;

  constructor(code: ChessAdapterErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'ChessAdapterError';
    this.code = code;
  }
}
