/**
 * Order-preserving u32 keys for canonical MoveIds (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3.4)
 *
 * key = (((ff·8 + fr)·8 + tf)·8 + tr)·5 + p, where files a..h and ranks 1..8 map to 0..7
 * and p is 0 for no promotion, then b = 1, n = 2, q = 3, r = 4
 *
 * compareMoveIds is JavaScript < on UTF-16 code units, and every character of a MoveId is ASCII
 * Each of the first four positions maps its alphabet to digits in increasing order, and the promotion letters b < n < q < r map to 1 < 2 < 3 < 4
 * Strings that differ within the first four characters are ordered by the first differing one, which is the most significant differing digit
 * Otherwise the four-character string is a prefix of the five-character one and sorts first, matching digit 0 below 1..4
 * So the encoding is an order isomorphism from the structural strings onto [0, MOVE_KEY_COUNT)
 */

import { toMoveId, type MoveId } from '../chess/move.js';
import { GpuSelectionError } from './errors.js';

/** Number of structural strings [a-h][1-8][a-h][1-8][bnqr]?, and one more than the largest key */
export const MOVE_KEY_COUNT = 64 * 64 * 5;

const STRUCTURAL = /^([a-h])([1-8])([a-h])([1-8])([bnqr])?$/;
const PROMOTIONS = ['', 'b', 'n', 'q', 'r'] as const;
const CODE_A = 'a'.charCodeAt(0);
const CODE_1 = '1'.charCodeAt(0);

/**
 * The key of a canonical MoveId
 *
 * The identifier must be canonical: toMoveId must return it unchanged, which excludes same-square moves and promotions off the last rank
 *
 * @throws GpuSelectionError with code 'move-order' for anything that is not a canonical MoveId
 */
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

/**
 * The MoveId of a key produced by encodeMoveKey
 *
 * @throws GpuSelectionError with code 'move-order' for a key outside [0, MOVE_KEY_COUNT) or one whose string is not canonical
 */
export function decodeMoveKey(key: number): MoveId {
  const text = structuralString(key);
  encodeMoveKey(text);
  return text as MoveId;
}

/**
 * The key of any string matching the structural pattern, canonical or not; exported for the exhaustive order test
 *
 * @throws GpuSelectionError with code 'move-order' when the string does not match [a-h][1-8][a-h][1-8][bnqr]?
 */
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

/**
 * The structural string of a key; the inverse of structuralKey
 *
 * @throws GpuSelectionError with code 'move-order' for a key outside [0, MOVE_KEY_COUNT)
 */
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
