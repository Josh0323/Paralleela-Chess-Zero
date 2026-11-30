// Order-preserving u32 keys for MoveIds, so the kernel breaks ties exactly like compareMoveIds
// key = (((ff·8 + fr)·8 + tf)·8 + tr)·5 + p, with files a..h and ranks 1..8 as 0..7, and p = 0 (none), b 1, n 2, q 3, r 4
// Each character maps to digits in the same order as its ASCII code, and a 4-character id sorts before its promotions
// (p = 0 below 1..4), so key order is exactly MoveId order

import { toMoveId, type MoveId } from '../chess/move.js';
import { GpuSelectionError } from './errors.js';

/** Number of structural strings [a-h][1-8][a-h][1-8][bnqr]?, and one more than the largest key */
export const MOVE_KEY_COUNT = 64 * 64 * 5;

const STRUCTURAL = /^([a-h])([1-8])([a-h])([1-8])([bnqr])?$/;
const PROMOTIONS = ['', 'b', 'n', 'q', 'r'] as const;
const CODE_A = 'a'.charCodeAt(0);
const CODE_1 = '1'.charCodeAt(0);

// Only canonical ids (toMoveId returns them unchanged), which excludes same-square moves and promotions off the last rank
export function encodeMoveKey(id: MoveId | string): number {
  const key = structuralKey(id);
  let canonical: string;
  try {
    canonical = toMoveId(id);
  } catch (error) {
    throw new GpuSelectionError('move-order', `${JSON.stringify(id)} is not a canonical MoveId`, { cause: error });
  }
  if (canonical !== id) {
    throw new GpuSelectionError('move-order', `${JSON.stringify(id)} is not canonical; its canonical form is ${canonical}`);
  }
  return key;
}

export function decodeMoveKey(key: number): MoveId {
  const text = structuralString(key);
  encodeMoveKey(text);
  return text as MoveId;
}

// The key of any string matching the structural pattern, canonical or not; exported for the exhaustive order test
export function structuralKey(text: unknown): number {
  const match = typeof text === 'string' ? STRUCTURAL.exec(text) : null;
  if (match === null) {
    throw new GpuSelectionError('move-order', `${JSON.stringify(text)} does not have the form of a UCI MoveId`);
  }
  const ff = match[1]!.charCodeAt(0) - CODE_A;
  const fr = match[2]!.charCodeAt(0) - CODE_1;
  const tf = match[3]!.charCodeAt(0) - CODE_A;
  const tr = match[4]!.charCodeAt(0) - CODE_1;
  const p = PROMOTIONS.indexOf((match[5] ?? '') as (typeof PROMOTIONS)[number]);
  return (((ff * 8 + fr) * 8 + tf) * 8 + tr) * 5 + p;
}

// The inverse of structuralKey
export function structuralString(key: number): string {
  if (!Number.isInteger(key) || key < 0 || key >= MOVE_KEY_COUNT) {
    throw new GpuSelectionError('move-order', `Move key ${String(key)} is outside [0, ${MOVE_KEY_COUNT})`);
  }
  const p = key % 5;
  let rest = (key - p) / 5;
  const tr = rest % 8;
  rest = (rest - tr) / 8;
  const tf = rest % 8;
  rest = (rest - tf) / 8;
  const fr = rest % 8;
  const ff = (rest - fr) / 8;
  return (
    String.fromCharCode(CODE_A + ff, CODE_1 + fr, CODE_A + tf, CODE_1 + tr) + PROMOTIONS[p]!
  );
}
