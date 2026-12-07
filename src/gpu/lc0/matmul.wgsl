// C = epilogue(activation(A · W + bias)), row-major, K and N multiples of 4; each thread computes a 4 × 4 block of C
// Named accumulators in the entry point: an indexed array made Metal spill (8× slower), and a function cost 4–8%
// The host prepends `alias S = f32;` or `enable f16; alias S = f16;`. MIXED (f16) adds each K tile's sum into f32; the
// epilogue is f32 because Mish overflows f16. SPLIT writes K chunk wg.z's product to partials for matmul_reduce

alias S4 = vec4<S>;

const NONE = 0u;
const MISH = 1u;
const SWISH = 2u;
const SQRRELU = 3u;
const RELU = 4u;
const RESIDUAL = 1u;
const GATE = 2u;

override MIXED = false;
override SPLIT = false;
override ACTIVATION = NONE;
override EPILOGUE = NONE;
override TILE_M = 64u;
override TILE_N = 64u;
override TILE_K = 16u;
override TM4 = TILE_M / 4u;
override TN4 = TILE_N / 4u;
override THREADS = TM4 * TN4;
override A_BLOCKS = TM4 * (TILE_K / 4u);
override W_LOADS = TILE_K * TN4 / THREADS;

struct Params {
  M: u32,
  N: u32,
  K: u32,
  // K per workgroup z: K itself without SPLIT
  k_chunk: u32,
  alpha: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> A: array<S4>;
@group(0) @binding(2) var<storage, read> W: array<S4>;
// A zero buffer stands in for a missing bias and unused epilogue inputs
@group(0) @binding(3) var<storage, read> bias: array<S4>;
@group(0) @binding(4) var<storage, read_write> C: array<S4>;
@group(0) @binding(5) var<storage, read> R: array<S4>;
@group(0) @binding(6) var<storage, read> G: array<S4>;
@group(0) @binding(7) var<storage, read> H: array<S4>;
@group(0) @binding(8) var<storage, read_write> partials: array<vec4f>;

// The A tile, transposed: As[k · TM4 + i] is rows 4i to 4i + 3 of column k
var<workgroup> As: array<S4, TILE_K * TM4>;
var<workgroup> Ws: array<S4, TILE_K * TN4>;

fn activate(x: vec4f) -> vec4f {
  var y = x;
  if (ACTIVATION == MISH) {
    // x · tanh(softplus(x)), rewritten so that tanh can't overflow
    let e = exp(min(x, vec4f(20.0)));
    let n = e * (e + 2.0);
    y = select(x * n / (n + 2.0), x, x > vec4f(20.0));
  }
  if (ACTIVATION == SWISH) {
    y = x / (1.0 + exp(-x));
  }
  if (ACTIVATION == SQRRELU) {
    let r = max(x, vec4f(0.0));
    y = r * r;
  }
  if (ACTIVATION == RELU) {
    y = max(x, vec4f(0.0));
  }
  return y;
}

fn finish(r: u32, c4: u32, sum: vec4f) {
  let n4 = p.N / 4u;
  var y = activate(sum + vec4f(bias[c4]));
  if (EPILOGUE == RESIDUAL) {
    y = y * p.alpha + vec4f(R[r * n4 + c4]);
  }
  if (EPILOGUE == GATE) {
    let g = (r % 64u) * n4 + c4;
    y = y * vec4f(G[g]) + vec4f(H[g]);
  }
  C[r * n4 + c4] = S4(y);
}

fn store(z: u32, r: u32, c4: u32, sum: vec4f) {
  if (SPLIT) {
    partials[(z * p.M + r) * (p.N / 4u) + c4] = sum;
  } else {
    finish(r, c4, sum);
  }
}

@compute @workgroup_size(TN4, TM4)
fn matmul(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row0 = wg.y * TILE_M;
  let col4 = wg.x * TN4;
  let t = lid.y * TN4 + lid.x;
  let k4 = p.K / 4u;
  let n4 = p.N / 4u;
  let k_begin = wg.z * p.k_chunk;
  let k_end = min(p.K, k_begin + p.k_chunk);
  var acc0 = vec4f(0.0);
  var acc1 = vec4f(0.0);
  var acc2 = vec4f(0.0);
  var acc3 = vec4f(0.0);
  var sum0 = S4(0.0);
  var sum1 = S4(0.0);
  var sum2 = S4(0.0);
  var sum3 = S4(0.0);
  for (var k0 = k_begin; k0 < k_end; k0 += TILE_K) {
    // Each 4 × 4 block of A is transposed whole: per-component writes to a shared vec4 would race
    for (var i = 0u; i < (A_BLOCKS + THREADS - 1u) / THREADS; i++) {
      let e = t + i * THREADS;
      if (e < A_BLOCKS) {
        let m4 = e / (TILE_K / 4u);
        let kq = e % (TILE_K / 4u);
        let row = row0 + m4 * 4u;
        let col = k0 / 4u + kq;
        let in_k = k0 + kq * 4u < k_end;
        var v0 = S4(0.0);
        var v1 = S4(0.0);
        var v2 = S4(0.0);
        var v3 = S4(0.0);
        if (in_k && row < p.M) { v0 = A[row * k4 + col]; }
        if (in_k && row + 1u < p.M) { v1 = A[(row + 1u) * k4 + col]; }
        if (in_k && row + 2u < p.M) { v2 = A[(row + 2u) * k4 + col]; }
        if (in_k && row + 3u < p.M) { v3 = A[(row + 3u) * k4 + col]; }
        let s = kq * 4u * TM4 + m4;
        As[s] = S4(v0.x, v1.x, v2.x, v3.x);
        As[s + TM4] = S4(v0.y, v1.y, v2.y, v3.y);
        As[s + 2u * TM4] = S4(v0.z, v1.z, v2.z, v3.z);
        As[s + 3u * TM4] = S4(v0.w, v1.w, v2.w, v3.w);
      }
    }
    for (var i = 0u; i < W_LOADS; i++) {
      let e = t + i * THREADS;
      let k = e / TN4;
      let nq = e % TN4;
      var v = S4(0.0);
      if (k0 + k < k_end && col4 + nq < n4) { v = W[(k0 + k) * n4 + col4 + nq]; }
      Ws[k * TN4 + nq] = v;
    }
    workgroupBarrier();
    for (var k = 0u; k < TILE_K; k++) {
      let a = As[k * TM4 + lid.y];
      let w = Ws[k * TN4 + lid.x];
      sum0 += a.x * w;
      sum1 += a.y * w;
      sum2 += a.z * w;
      sum3 += a.w * w;
    }
    if (MIXED) {
      acc0 += vec4f(sum0);
      acc1 += vec4f(sum1);
      acc2 += vec4f(sum2);
      acc3 += vec4f(sum3);
      sum0 = S4(0.0);
      sum1 = S4(0.0);
      sum2 = S4(0.0);
      sum3 = S4(0.0);
    }
    workgroupBarrier();
  }
  if (!MIXED) {
    acc0 = vec4f(sum0);
    acc1 = vec4f(sum1);
    acc2 = vec4f(sum2);
    acc3 = vec4f(sum3);
  }
  let r = row0 + lid.y * 4u;
  let c4 = col4 + lid.x;
  if (c4 < n4) {
    if (r < p.M) { store(wg.z, r, c4, acc0); }
    if (r + 1u < p.M) { store(wg.z, r + 1u, c4, acc1); }
    if (r + 2u < p.M) { store(wg.z, r + 2u, c4, acc2); }
    if (r + 3u < p.M) { store(wg.z, r + 3u, c4, acc3); }
  }
}

@compute @workgroup_size(256)
fn matmul_reduce(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = gid.y * groups.x * 256u + gid.x;
  let n4 = p.N / 4u;
  let size = p.M * n4;
  if (i < size) {
    let chunks = (p.K + p.k_chunk - 1u) / p.k_chunk;
    var sum = vec4f(0.0);
    for (var z = 0u; z < chunks; z++) { sum += partials[z * size + i]; }
    finish(i / n4, i % n4, sum);
  }
}
