/**
 * float32 → IEEE 754 binary16 conversion for uploading f16 weights
 *
 * Rounds to nearest, ties to even, like a GPU's f32 → f16 conversion; values beyond the f16 range become ±Infinity,
 * and values below its smallest subnormal become ±0. Float16Array is used when the runtime has it (Node 24, recent browsers)
 */

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** The binary16 bits of x */
export function toHalfBits(x: number): number {
  f32[0] = x;
  const bits = u32[0]!;
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const mantissa = bits & 0x7fffff;
  if (exponent === 0xff) return sign | 0x7c00 | (mantissa !== 0 ? 0x200 : 0); // Infinity or NaN
  const e = exponent - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00; // overflow
  if (e <= 0) {
    // Subnormal or zero: shift the full significand (with its implicit 1) right, rounding to nearest even
    if (e < -10) return sign;
    const significand = mantissa | 0x800000;
    const shift = 14 - e;
    const half = significand >>> shift;
    const rest = significand & ((1 << shift) - 1);
    const midpoint = 1 << (shift - 1);
    return sign | (half + (rest > midpoint || (rest === midpoint && (half & 1) === 1) ? 1 : 0));
  }
  const half = (e << 10) | (mantissa >>> 13);
  const rest = mantissa & 0x1fff;
  // A carry out of the mantissa correctly increments the exponent, up to Infinity
  return sign | (half + (rest > 0x1000 || (rest === 0x1000 && (half & 1) === 1) ? 1 : 0));
}

type Float16ArrayConstructor = new (length: number) => { set(values: ArrayLike<number>): void; readonly buffer: ArrayBuffer };

/** The values of data as binary16, in a Uint16Array */
export function toHalf(data: Float32Array): Uint16Array {
  const native = (globalThis as { Float16Array?: Float16ArrayConstructor }).Float16Array;
  if (native !== undefined) {
    const out = new native(data.length);
    out.set(data);
    return new Uint16Array(out.buffer);
  }
  const out = new Uint16Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = toHalfBits(data[i]!);
  return out;
}
