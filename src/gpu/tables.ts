/**
 * CPU-generated lookup tables for the exploration coefficient and the square root (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3.5)
 *
 * C[n] = fround(explorationCoefficient(schedule, n)) reuses the Stage 1 function, so both schedules are exactly the CPU's,
 * including the log1p path and its overflow branch; the GPU never reimplements a schedule
 * S[n] = fround(Math.sqrt(n)) gives S[0] = 0 exactly, so a node with no visits gets an exploration bonus of exactly 0, as on the CPU
 * WGSL's own sqrt and log are not correctly rounded, which is why the GPU reads these values instead of computing them
 */

import { assertUnitValue } from '../search/errors.js';
import { assertExplorationSchedule, explorationCoefficient } from '../search/exploration.js';
import type { PuctOptions } from '../search/select.js';
import { GpuSelectionError } from './errors.js';
import { MAX_TABLE_LENGTH, TABLE_COEFFICIENT_MIN, TABLE_PRODUCT_LIMIT } from './layout.js';

export interface SelectionTables {
  /** L: valid indices are 0..L−1 */
  readonly length: number;
  /** C[0..L) followed by S[0..L), as uploaded to the tables binding */
  readonly packed: Float32Array;
  /** fround(unvisitedValue), as written to Params */
  readonly unvisitedValue32: number;
  /** The validated, frozen options the tables were built from */
  readonly options: PuctOptions;
}

/**
 * Builds the tables for parent visit counts n = 0..length−1
 *
 * @param length - L, normally IndexedTree.maxVisitSum + 1
 * @throws GpuSelectionError with code 'invalid-options' for malformed options (the Stage 1 error is the cause) or a non-integer length
 * @throws GpuSelectionError with code 'bound-exceeded' for a length above 2^20
 * @throws GpuSelectionError with code 'table-underflow' when some C32[n] < 2^-100, or 'table-overflow' when some C32[n] · S32[n] ≥ 2^120
 */
export function buildSelectionTables(options: PuctOptions, length: number): SelectionTables {
  let frozen: PuctOptions;
  try {
    if (typeof options !== 'object' || options === null) throw new TypeError('PUCT options must be an object');
    assertExplorationSchedule(options.exploration);
    assertUnitValue(options.unvisitedValue, 'unvisitedValue');
    frozen = Object.freeze({ exploration: Object.freeze({ ...options.exploration }), unvisitedValue: options.unvisitedValue });
  } catch (error) {
    throw new GpuSelectionError('invalid-options', `Invalid PUCT options: ${(error as Error).message}`, { cause: error });
  }
  if (!Number.isSafeInteger(length) || length < 1) {
    throw new GpuSelectionError('invalid-options', `Table length must be a positive integer, received ${String(length)}`);
  }
  if (length > MAX_TABLE_LENGTH) {
    throw new GpuSelectionError('bound-exceeded', `Table length ${length} exceeds the bound ${MAX_TABLE_LENGTH}`);
  }

  const packed = new Float32Array(2 * length);
  for (let n = 0; n < length; n++) {
    const c = Math.fround(explorationCoefficient(frozen.exploration, n));
    const s = Math.fround(Math.sqrt(n));
    if (!(c >= TABLE_COEFFICIENT_MIN)) {
      throw new GpuSelectionError('table-underflow', `C[${n}] = ${c} is below 2^-100, outside the float32 error model`);
    }
    // The f64 product of two f32 values is exact, so this comparison has no rounding of its own
    if (!Number.isFinite(c) || !(c * s < TABLE_PRODUCT_LIMIT)) {
      throw new GpuSelectionError('table-overflow', `C[${n}] · S[${n}] = ${c * s} is not below 2^120, so a float32 score could overflow`);
    }
    packed[n] = c;
    packed[length + n] = s;
  }
  return Object.freeze({ length, packed, unvisitedValue32: Math.fround(frozen.unvisitedValue), options: frozen });
}
