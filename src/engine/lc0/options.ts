import { Lc0Error } from './errors.js';

// Keys of ModelEntry.options read by the lc0 evaluator
// Only the 'classical-112' input format is implemented; others are rejected because a wrong encoding fails silently
// policyTemperature divides the legal-move logits before the softmax; 1 is the network's own distribution (lc0 searches with 1.359)
export interface Lc0ModelOptions {
  readonly inputFormat: 'classical-112';
  readonly policyTemperature: number;
}

export const DEFAULT_LC0_OPTIONS: Lc0ModelOptions = Object.freeze({ inputFormat: 'classical-112', policyTemperature: 1 });

export function parseLc0Options(options: Readonly<Record<string, unknown>> | undefined): Lc0ModelOptions {
  const inputFormat = options?.['inputFormat'] ?? DEFAULT_LC0_OPTIONS.inputFormat;
  if (inputFormat !== 'classical-112') {
    throw new Lc0Error('unsupported-input-format', `Input format ${JSON.stringify(inputFormat)} is not implemented; only 'classical-112' is`);
  }
  const policyTemperature = options?.['policyTemperature'] ?? DEFAULT_LC0_OPTIONS.policyTemperature;
  if (typeof policyTemperature !== 'number' || !Number.isFinite(policyTemperature) || policyTemperature <= 0) {
    throw new Lc0Error('invalid-option', `policyTemperature must be a positive finite number, received ${String(policyTemperature)}`);
  }
  return Object.freeze({ inputFormat, policyTemperature });
}
