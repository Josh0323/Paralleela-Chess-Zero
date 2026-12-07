// The heads' last layers; out holds every position's policy logits, then win/draw/loss, then moves left
// The host prepends S, as in matmul.wgsl

override POLICY_SIZE: u32;
// qk holds each square's DEPTH query channels, then its DEPTH key channels
override DEPTH: u32;
override VALUE_HIDDEN: u32;
override MOVES_LEFT_HIDDEN: u32;

struct Params {
  positions: u32,
  policy_scale: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> qk: array<S>;
@group(0) @binding(3) var<storage, read> promotion: array<S>;
@group(0) @binding(4) var<storage, read> policy_map: array<u32>;
@group(0) @binding(5) var<storage, read> value: array<S>;
@group(0) @binding(6) var<storage, read> value_weights: array<S>;
@group(0) @binding(7) var<storage, read> value_bias: array<S>;
@group(0) @binding(8) var<storage, read> moves_left: array<S>;
@group(0) @binding(9) var<storage, read> moves_left_weights: array<S>;
@group(0) @binding(10) var<storage, read> moves_left_bias: array<S>;

fn dot_qk(b: u32, src: u32, dst: u32) -> f32 {
  let q = (b * 64u + src) * 2u * DEPTH;
  let k = (b * 64u + dst) * 2u * DEPTH + DEPTH;
  var sum = 0.0;
  for (var c = 0u; c < DEPTH; c++) { sum += f32(qk[q + c]) * f32(qk[k + c]); }
  return sum;
}

// policy_map entries are src · 64 + dst, or 4096 + srcFile · 24 + dstFile · 3 + piece for a seventh-rank promotion
@compute @workgroup_size(256)
fn policy_logits(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = gid.y * groups.x * 256u + gid.x;
  if (i < p.positions * POLICY_SIZE) {
    let b = i / POLICY_SIZE;
    let raw = policy_map[i % POLICY_SIZE];
    var logit = 0.0;
    if (raw < 4096u) {
      logit = dot_qk(b, raw / 64u, raw % 64u) * p.policy_scale;
    } else {
      let r = raw - 4096u;
      let src = 48u + r / 24u;
      let dst = 56u + (r % 24u) / 3u;
      let piece = r % 3u;
      let k = (b * 64u + dst) * 2u * DEPTH + DEPTH;
      var offset = 0.0;
      for (var c = 0u; c < DEPTH; c++) {
        offset += f32(qk[k + c]) * (f32(promotion[c * 4u + piece]) + f32(promotion[c * 4u + 3u]));
      }
      logit = dot_qk(b, src, dst) * p.policy_scale + offset;
    }
    out[i] = logit;
  }
}

// One thread per position
@compute @workgroup_size(64)
fn value_outputs(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b < p.positions) {
    var z = vec3f(f32(value_bias[0]), f32(value_bias[1]), f32(value_bias[2]));
    for (var k = 0u; k < VALUE_HIDDEN; k++) {
      let w = vec3f(f32(value_weights[k * 3u]), f32(value_weights[k * 3u + 1u]), f32(value_weights[k * 3u + 2u]));
      z += f32(value[b * VALUE_HIDDEN + k]) * w;
    }
    let e = exp(z - max(z.x, max(z.y, z.z)));
    let wdl = e / (e.x + e.y + e.z);
    let wdl_base = p.positions * POLICY_SIZE + b * 3u;
    out[wdl_base] = wdl.x;
    out[wdl_base + 1u] = wdl.y;
    out[wdl_base + 2u] = wdl.z;
    var ml = f32(moves_left_bias[0]);
    for (var k = 0u; k < MOVES_LEFT_HIDDEN; k++) { ml += f32(moves_left[b * MOVES_LEFT_HIDDEN + k]) * f32(moves_left_weights[k]); }
    out[p.positions * (POLICY_SIZE + 3u) + b] = max(ml, 0.0);
  }
}
