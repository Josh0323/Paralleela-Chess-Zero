// In-place LayerNorm in f32, one workgroup per row; with GATE, then y · G[row mod 64] + H[row mod 64]
// The host prepends S, as in matmul.wgsl

override GATE = false;
const WORKGROUP = 64u;

struct Params {
  rows: u32,
  C: u32,
  epsilon: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> X: array<S>;
@group(0) @binding(2) var<storage, read> gamma: array<S>;
@group(0) @binding(3) var<storage, read> beta: array<S>;
// Bound to zeros without GATE
@group(0) @binding(4) var<storage, read> G: array<S>;
@group(0) @binding(5) var<storage, read> H: array<S>;

var<workgroup> partial_sums: array<f32, WORKGROUP>;

fn workgroup_sum(lane: u32, x: f32) -> f32 {
  partial_sums[lane] = x;
  workgroupBarrier();
  for (var stride = WORKGROUP / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) { partial_sums[lane] += partial_sums[lane + stride]; }
    workgroupBarrier();
  }
  let total = partial_sums[0];
  workgroupBarrier();
  return total;
}

@compute @workgroup_size(WORKGROUP)
fn layer_norm(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  // Uniform across the workgroup, as workgroup_sum's barriers require
  let row = wg.y * groups.x + wg.x;
  if (row < p.rows) {
    let base = row * p.C;
    var sum = 0.0;
    for (var i = lid.x; i < p.C; i += WORKGROUP) { sum += f32(X[base + i]); }
    let mean = workgroup_sum(lid.x, sum) / f32(p.C);
    var squares = 0.0;
    for (var i = lid.x; i < p.C; i += WORKGROUP) {
      let d = f32(X[base + i]) - mean;
      squares += d * d;
    }
    let scale = inverseSqrt(workgroup_sum(lid.x, squares) / f32(p.C) + p.epsilon);
    let g = (row % 64u) * p.C;
    for (var i = lid.x; i < p.C; i += WORKGROUP) {
      var y = (f32(X[base + i]) - mean) * scale * f32(gamma[i]) + f32(beta[i]);
      if (GATE) { y = y * f32(G[g + i]) + f32(H[g + i]); }
      X[base + i] = S(y);
    }
  }
}
