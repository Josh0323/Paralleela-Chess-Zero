// lowbias32 integer hash by Chris Wellons, a bijection on u32
export function hash32(x: number): number {
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

// Counter-based: draw i is a pure function of (seed, i)
// Floats use 24 bits so they are exact in both f32 and f64
export function createRng(seed: number): () => number {
  const key = hash32(seed >>> 0);
  let counter = 0;
  return () => (hash32((key ^ counter++) >>> 0) >>> 8) / 16777216;
}
