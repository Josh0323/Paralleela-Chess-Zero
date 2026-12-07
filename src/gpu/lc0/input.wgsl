// The input embedding's rows: each square's planes, then its position encoding
// The host prepends S, as in matmul.wgsl

override PLANES: u32;
override POSITION_CHANNELS: u32;
// PE_DENSE: position has a row per square of each position, computed from its first SLICE planes
override PER_POSITION = false;
override SLICE: u32;

struct Params {
  positions: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> planes: array<f32>;
@group(0) @binding(2) var<storage, read> position: array<S>;
@group(0) @binding(3) var<storage, read_write> out: array<S>;

@compute @workgroup_size(256)
fn embed_input(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = gid.y * groups.x * 256u + gid.x;
  let width = PLANES + POSITION_CHANNELS;
  if (i < p.positions * 64u * width) {
    let r = i / width;
    let c = i % width;
    let b = r / 64u;
    let s = r % 64u;
    if (c < PLANES) {
      out[i] = S(planes[(b * PLANES + c) * 64u + s]);
    } else {
      out[i] = position[select(s, r, PER_POSITION) * POSITION_CHANNELS + c - PLANES];
    }
  }
}

// out[b][s · SLICE + c] = planes[b][c][s]
@compute @workgroup_size(256)
fn plane_slice(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = gid.y * groups.x * 256u + gid.x;
  if (i < p.positions * 64u * SLICE) {
    let b = i / (64u * SLICE);
    let s = (i / SLICE) % 64u;
    let c = i % SLICE;
    out[i] = S(planes[(b * PLANES + c) * 64u + s]);
  }
}
