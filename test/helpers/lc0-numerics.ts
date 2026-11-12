/**
 * Bit-exact copies of lc0's numeric shortcuts, so test output can be compared with lc0's printed P exactly
 *
 * FastExp: lc0 v0.32.1 src/utils/fastmath.h, a quadratic 2^x approximation with about 0.1% relative error
 * PackP:   lc0 v0.32.1 Edge::SetP and Edge::GetP, which store a prior in 16 bits
 * The evaluator itself uses an exact softmax; these exist only to remove lc0's rounding from the comparison
 */

const f32 = new Float32Array(1);
const i32 = new Int32Array(f32.buffer);
const u32 = new Uint32Array(f32.buffer);

function fastExp2(a: number): number {
  a = Math.fround(a);
  if (a < -126) return 0;
  const exponent = a < 0 ? Math.trunc(a - 1) : Math.trunc(a);
  const fraction = Math.fround(a - exponent);
  f32[0] = 1 + fraction * (0.6602339 + 0.33976606 * fraction);
  i32[0] = i32[0]! + (exponent << 23);
  return f32[0]!;
}

export function fastExp(a: number): number {
  return fastExp2(Math.fround(1.44269504 * a));
}

export function packP(p: number): number {
  f32[0] = p;
  const t = i32[0]! + ((1 << 11) - (3 << 28));
  const packed = t < 0 ? 0 : (t >>> 12) & 0xffff;
  u32[0] = ((packed << 12) | (3 << 28)) >>> 0;
  return f32[0]!;
}

/** Legal-move priors as lc0 computes, stores and prints them, for logits at the given policy indices */
export function lc0Priors(logits: Float32Array, indices: readonly number[]): number[] {
  const xs = indices.map((index) => logits[index]!);
  const max = Math.max(...xs);
  const weights = xs.map((x) => fastExp(x - max));
  const sum = weights.reduce((total, w) => total + w, 0);
  return weights.map((w) => packP(w / sum));
}
