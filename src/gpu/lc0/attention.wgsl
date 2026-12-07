// Self-attention with the smolgen bias, one workgroup per (head, position) and one thread per query square
// An online softmax, since 64 scores in an indexed array would spill
// The host prepends S, and the head depth / 4 as the const D4, since it sizes function-scope arrays

alias S4 = vec4<S>;

override HEADS: u32;
override E4 = HEADS * D4;

struct Params {
  scale: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<S4>;
@group(0) @binding(2) var<storage, read> smolgen: array<S4>;
@group(0) @binding(3) var<storage, read_write> out: array<S4>;

var<workgroup> Ks: array<S4, 64 * D4>;
var<workgroup> Vs: array<S4, 64 * D4>;

@compute @workgroup_size(64)
fn attention(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let h = wg.x;
  let b = wg.y;
  let q = lid.x;
  for (var i = q; i < 64u * D4; i += 64u) {
    let base = (b * 64u + i / D4) * 3u * E4 + h * D4 + i % D4;
    Ks[i] = qkv[base + E4];
    Vs[i] = qkv[base + 2u * E4];
  }
  workgroupBarrier();

  var query: array<S4, D4>;
  let q_base = (b * 64u + q) * 3u * E4 + h * D4;
  for (var d = 0u; d < D4; d++) { query[d] = S4(vec4f(qkv[q_base + d]) * p.scale); }

  var acc: array<vec4f, D4>;
  var m = -3.402823e38;
  var l = 0.0;
  let bias_base = ((b * HEADS + h) * 64u + q) * 16u;
  for (var k4 = 0u; k4 < 16u; k4++) {
    let bias = vec4f(smolgen[bias_base + k4]);
    for (var j = 0u; j < 4u; j++) {
      let k = k4 * 4u + j;
      var dot4 = S4(0.0);
      for (var d = 0u; d < D4; d++) { dot4 += query[d] * Ks[k * D4 + d]; }
      let x = f32(dot4.x + dot4.y + dot4.z + dot4.w) + bias[j];
      if (x > m) {
        let c = exp(m - x);
        l *= c;
        for (var d = 0u; d < D4; d++) { acc[d] *= c; }
        m = x;
      }
      let e = exp(x - m);
      l += e;
      for (var d = 0u; d < D4; d++) { acc[d] += e * vec4f(Vs[k * D4 + d]); }
    }
  }
  let inv = 1.0 / l;
  let out_base = (b * 64u + q) * E4 + h * D4;
  for (var d = 0u; d < D4; d++) { out[out_base + d] = S4(acc[d] * inv); }
}
