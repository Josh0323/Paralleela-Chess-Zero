import { Lc0Error } from './errors.js';

/**
 * Keys of ModelEntry.options read by the lc0 evaluator
 *
 * inputFormat names the network's input encoding as printed by `lc0 describenet`; only 'classical-112'
 * (INPUT_CLASSICAL_112_PLANE) is implemented, and other formats are rejected because a wrong encoding fails silently
 * policyTemperature divides the legal-move logits before the softmax; 1 gives the network's own distribution,
 * and lc0's search default (PolicyTemperature) is 1.359
 */
export interface Lc0ModelOptions {
  readonly inputFormat: 'classical-112';
  readonly policyTemperature: number;
}

export const DEFAULT_LC0_OPTIONS: Lc0ModelOptions = Object.freeze({ inputFormat: 'classical-112', policyTemperature: 1 });

/**
 * Validates the options of a models.json entry, filling in defaults for missing keys
 *
 * @throws Lc0Error with code 'unsupported-input-format' or 'invalid-option'
 */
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
