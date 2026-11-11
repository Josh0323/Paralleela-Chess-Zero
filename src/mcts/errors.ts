/**
 * Error codes let callers distinguish search misuse, evaluator faults, and internal bugs without parsing messages
 *
 * 'invalid-options' means the root, the evaluator, or the options object has the wrong shape
 * 'unsupported-params' means search parameters request something this serial CPU search does not do, such as a nonzero move temperature
 * 'terminal-root' means a simulation or a move choice was requested for a finished game
 * 'no-visits' means a move choice or visit distribution was requested before any simulation completed
 * 'invalid-budget' means a simulation count is not a nonnegative safe integer
 * 'invalid-evaluation' means an evaluator result has the wrong shape, the wrong move set, or a malformed WDL
 * 'evaluator-failed' means the evaluator threw or its promise rejected; the original error is the cause
 * 'reentrant-call' means a simulation was requested while another one was still pending
 * 'invariant-violation' means the tree broke one of its documented invariants, which indicates a bug
 *
 * Messages are self-contained because the UI's worker forwards only error.message
 * Stage 0 ChessAdapterError and Stage 1 SearchError are propagated unchanged rather than wrapped
 */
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

/** The error type thrown by the serial search for its own failures */
export class MctsError extends Error {
  readonly code: MctsErrorCode;

  constructor(code: MctsErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'MctsError';
    this.code = code;
  }
}
