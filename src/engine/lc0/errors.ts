export type Lc0ErrorCode =
  | 'unsupported-input-format'
  | 'invalid-option'
  | 'unmapped-move'
  | 'invalid-history'
  | 'invalid-network-output';

export class Lc0Error extends Error {
  readonly code: Lc0ErrorCode;

  constructor(code: Lc0ErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'Lc0Error';
    this.code = code;
  }
}
