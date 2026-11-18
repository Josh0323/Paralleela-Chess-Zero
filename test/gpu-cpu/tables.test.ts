/**
 * TBL-1 to TBL-5 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3.5, §9.1): the CPU-generated C[n] and S[n] tables
 */

import { describe, expect, it } from 'vitest';

import { PMCTS_V4_TABLE1_PUCT, explorationCoefficient, type ExplorationSchedule, type PuctOptions } from '../../src/index.js';
import { MAX_TABLE_LENGTH } from '../../src/gpu/layout.js';
import { buildSelectionTables } from '../../src/gpu/tables.js';
import { expectGpuError } from '../helpers/gpu.js';

const SCHEDULES: [string, ExplorationSchedule][] = [
  ['constant 0.25', { kind: 'constant', cPuct: 0.25 }],
  ['constant 1', { kind: 'constant', cPuct: 1 }],
  ['constant 2.5', { kind: 'constant', cPuct: 2.5 }],
  ['constant 10', { kind: 'constant', cPuct: 10 }],
  ['Table 1', PMCTS_V4_TABLE1_PUCT],
  ['dynamic cBase 1', { kind: 'pmcts-dynamic', cInit: 1.25, cBase: 1 }],
  ['dynamic cBase 1e9', { kind: 'pmcts-dynamic', cInit: 1.25, cBase: 1e9 }],
];

const options = (exploration: ExplorationSchedule, unvisitedValue = 0): PuctOptions => ({ exploration, unvisitedValue });
const U = 2 ** -24;

describe.each(SCHEDULES)('tables for %s', (_name, schedule) => {
  const L = 801;
  const tables = buildSelectionTables(options(schedule), L);
  const C = tables.packed.subarray(0, L);
  const S = tables.packed.subarray(L);

  it('TBL-1: equal bit for bit to fround of the Stage 1 coefficient and of Math.sqrt', () => {
    expect(tables.length).toBe(L);
    expect(tables.packed).toHaveLength(2 * L);
    for (let n = 0; n < L; n++) {
      expect(Object.is(C[n], Math.fround(explorationCoefficient(schedule, n))), `C[${n}]`).toBe(true);
      expect(Object.is(S[n], Math.fround(Math.sqrt(n))), `S[${n}]`).toBe(true);
    }
  });

  it('TBL-2: relative error at most 2^-24 against the f64 values', () => {
    for (let n = 0; n < L; n++) {
      const c64 = explorationCoefficient(schedule, n);
      const s64 = Math.sqrt(n);
      expect(Math.abs(C[n]! - c64)).toBeLessThanOrEqual(U * c64);
      expect(Math.abs(S[n]! - s64)).toBeLessThanOrEqual(U * s64);
    }
  });

  it('TBL-3: S[k²] = k exactly and S[0] = 0, so a node with no visits has bonus 0', () => {
    expect(Object.is(S[0], 0)).toBe(true);
    for (let k = 0; k * k < L; k++) expect(S[k * k]).toBe(k);
  });

  it('TBL-4: S is nondecreasing; C is constant or nondecreasing according to the schedule', () => {
    for (let n = 1; n < L; n++) {
      expect(S[n]!).toBeGreaterThanOrEqual(S[n - 1]!);
      if (schedule.kind === 'constant') expect(C[n]).toBe(Math.fround(schedule.cPuct));
      else expect(C[n]!).toBeGreaterThanOrEqual(C[n - 1]!);
    }
  });
});

describe('TBL-1 to TBL-3 at the largest table length', () => {
  it('builds 2^20 entries for Table 1 and keeps them exact', () => {
    const tables = buildSelectionTables(options(PMCTS_V4_TABLE1_PUCT), MAX_TABLE_LENGTH);
    const L = MAX_TABLE_LENGTH;
    for (const n of [0, 1, 2, 19652, L - 2, L - 1]) {
      expect(tables.packed[n]).toBe(Math.fround(explorationCoefficient(PMCTS_V4_TABLE1_PUCT, n)));
      expect(tables.packed[L + n]).toBe(Math.fround(Math.sqrt(n)));
    }
    expect(tables.packed[L + 1024 * 1024 - 1]).toBe(Math.fround(Math.sqrt(L - 1)));
  });
});

describe('TBL-5: rejections and options handling', () => {
  it.each([0, -1, 1.5, Number.NaN, Infinity, '8' as unknown as number])('rejects table length %s', (length) => {
    expectGpuError(() => buildSelectionTables(options(PMCTS_V4_TABLE1_PUCT), length), 'invalid-options');
  });

  it('rejects a length above 2^20 and accepts 1', () => {
    expectGpuError(() => buildSelectionTables(options(PMCTS_V4_TABLE1_PUCT), MAX_TABLE_LENGTH + 1), 'bound-exceeded');
    expect(buildSelectionTables(options(PMCTS_V4_TABLE1_PUCT), 1).packed).toHaveLength(2);
  });

  it.each([
    ['null options', null],
    ['cPuct 0', options({ kind: 'constant', cPuct: 0 })],
    ['unknown kind', options({ kind: 'linear' } as unknown as ExplorationSchedule)],
    ['cBase negative', options({ kind: 'pmcts-dynamic', cInit: 1.25, cBase: -1 })],
    ['unvisitedValue 2', options(PMCTS_V4_TABLE1_PUCT, 2)],
    ['unvisitedValue NaN', options(PMCTS_V4_TABLE1_PUCT, Number.NaN)],
  ])('rejects %s with the Stage 1 error as the cause', (_name, value) => {
    const error = expectGpuError(() => buildSelectionTables(value as PuctOptions, 10), 'invalid-options');
    if (value !== null) expect((error.cause as { name?: string }).name).toBe('SearchError');
  });

  it('rejects a coefficient below 2^-100 (table-underflow)', () => {
    expectGpuError(() => buildSelectionTables(options({ kind: 'constant', cPuct: 1e-31 }), 4), 'table-underflow');
    expect(() => buildSelectionTables(options({ kind: 'constant', cPuct: 1e-30 }), 4)).not.toThrow();
  });

  it('rejects C · S at or above 2^120, including a coefficient that rounds to float32 infinity (table-overflow)', () => {
    // With L = 1025 the largest entry is S[1024] = 32 exactly, so 2^115 · 32 = 2^120 is rejected and 2^114 · 32 = 2^119 is not
    expectGpuError(() => buildSelectionTables(options({ kind: 'constant', cPuct: 2 ** 115 }), 1025), 'table-overflow');
    expect(() => buildSelectionTables(options({ kind: 'constant', cPuct: 2 ** 114 }), 1025)).not.toThrow();
    expectGpuError(() => buildSelectionTables(options({ kind: 'constant', cPuct: 1e39 }), 2), 'table-overflow');
    // n = 0 has S = 0, so a single-entry table never overflows unless C itself is infinite in float32
    expect(() => buildSelectionTables(options({ kind: 'constant', cPuct: 1e38 }), 1)).not.toThrow();
  });

  it('stores fround(unvisitedValue) and a frozen copy of the options', () => {
    const input = options({ kind: 'constant', cPuct: 1.5 }, 0.1);
    const tables = buildSelectionTables(input, 3);
    expect(tables.unvisitedValue32).toBe(Math.fround(0.1));
    expect(tables.options).toEqual(input);
    expect(tables.options).not.toBe(input);
    expect(Object.isFrozen(tables.options) && Object.isFrozen(tables.options.exploration)).toBe(true);
  });
});
