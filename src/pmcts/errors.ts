/**
 * Errors raised by the Phase B particle search (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md)
 *
 * 'invalid-options' means malformed search options, root, evaluator or selector
 * 'terminal-root' means the root position is already finished
 * 'budget-exhausted' means more iterations were requested than the tree was allocated for (capacity N·M + 1, Alg. 2 step 1)
 * 'rng-range' means the counter (i + 1)·N·D would exceed 2^32 (§5.2)
 * 'depth-overflow' means a particle needed more than maxDepth steps (§5.2)
 * 'invalid-selection' means a selector returned paths that fail structural validation
 * 'invariant-violation' means an internal consistency check failed
 * 'reentrant-call' means an iteration was started while another was pending
 */
export type PmctsErrorCode =
  | 'invalid-options'
  | 'terminal-root'
  | 'budget-exhausted'
  | 'rng-range'
  | 'depth-overflow'
  | 'invalid-selection'
  | 'invariant-violation'
  | 'reentrant-call';

export class PmctsError extends Error {
  readonly code: PmctsErrorCode;

  constructor(code: PmctsErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'PmctsError';
    this.code = code;
  }
}
