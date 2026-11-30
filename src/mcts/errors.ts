export type MctsErrorCode =
  | 'invalid-options'
  | 'unsupported-params'
  | 'terminal-root'
  | 'no-visits'
  | 'invalid-budget'
  | 'invalid-evaluation'
  | 'evaluator-failed'
  | 'reentrant-call'
  | 'invariant-violation';

// Messages are self-contained because the UI's worker forwards only error.message
export class MctsError extends Error {
  readonly code: MctsErrorCode;

  constructor(code: MctsErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'MctsError';
    this.code = code;
  }
}
