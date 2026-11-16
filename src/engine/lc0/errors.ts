/**
 * Error codes let callers distinguish evaluator setup problems from bad network output without parsing messages
 *
 * 'unsupported-input-format' means the model's input format is not one this encoder implements
 * 'invalid-option' means a models.json option for the lc0 evaluator has the wrong type or range
 * 'unmapped-move' means a legal move has no entry in the 1858-move policy table, which indicates a mapping bug
 * 'invalid-history' means the position history could not be replayed into FENs
 * 'invalid-network-output' means the network returned tensors of the wrong size or non-finite values
 */
export type Lc0ErrorCode =
  | 'unsupported-input-format'
  | 'invalid-option'
  | 'unmapped-move'
  | 'invalid-history'
  | 'invalid-network-output';

/** The single error type thrown by the lc0 evaluator */
export class Lc0Error extends Error {
  readonly code: Lc0ErrorCode;

  constructor(code: Lc0ErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'Lc0Error';
    this.code = code;
  }
}
