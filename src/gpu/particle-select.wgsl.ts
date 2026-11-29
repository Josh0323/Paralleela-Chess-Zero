/**
 * Phase B particle selection kernel (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §7)
 *
 * One invocation per particle. Each invocation walks from the root on its own, drawing u = hash32(key ^ counter) >> 8 and taking the
 * first edge with u < T_a, and writes only its own path region and end record. There are no atomics, no barriers and no shared
 * mutable state, so particles traverse concurrently and the result is a pure function of the inputs. The kernel performs no
 * floating-point arithmetic: every decision is an integer comparison, matching src/pmcts/select-cpu.ts exactly
 */

export const PARTICLE_WORKGROUP_SIZE = 64;
export const PARTICLE_PARAMS_BYTES = 32;
export const PARTICLE_END_BYTES = 16;

export const PARTICLE_BINDINGS = Object.freeze({ nodes: 0, child: 1, thresh: 2, paths: 3, ends: 4, params: 5 });

/** ends[n].status */
export const PARTICLE_STATUS = Object.freeze({
  OK: 0,
  INVALID_NODE: 1,
  TERMINAL_NODE: 2,
  EMPTY_NODE: 3,
  DEPTH_OVERFLOW: 4,
  INVALID_SLOT: 5,
});

export const PARTICLE_WGSL = /* wgsl */ `
const NONE: u32 = 0xffffffffu;
const KIND_EXPANDED: u32 = 0u;
const END_LEAF: u32 = 0u;
const END_TERMINAL: u32 = 1u;

struct Node { edgeStart: u32, edgeCount: u32, kind: u32, reserved: u32 }
struct End { length: u32, kind: u32, status: u32, node: u32 }
struct Params {
  nodeCount: u32,
  edgeCount: u32,
  particles: u32,
  maxDepth: u32,
  key: u32,
  ctrBase: u32,
  reserved0: u32,
  reserved1: u32,
}

@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> child: array<u32>;
@group(0) @binding(2) var<storage, read> thresh: array<u32>;
@group(0) @binding(3) var<storage, read_write> paths: array<u32>;
@group(0) @binding(4) var<storage, read_write> ends: array<End>;
@group(0) @binding(5) var<uniform> params: Params;

// lowbias32 (src/engine/rng.ts hash32): u32 multiplication wraps, as Math.imul does
fn hash32(x0: u32) -> u32 {
  var x = x0;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

@compute @workgroup_size(${PARTICLE_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= params.particles) { return; }
  let base = n * params.maxDepth;
  var node = 0u;
  var t = 0u;
  loop {
    if (node >= params.nodeCount) { ends[n] = End(t, 0u, ${1}u, node); return; }
    let h = nodes[node];
    if (h.kind != KIND_EXPANDED) { ends[n] = End(t, 0u, ${2}u, node); return; }
    if (h.edgeCount == 0u) { ends[n] = End(t, 0u, ${3}u, node); return; }
    if (t >= params.maxDepth) { ends[n] = End(t, 0u, ${4}u, node); return; }
    if (h.edgeStart + h.edgeCount > params.edgeCount) { ends[n] = End(t, 0u, ${5}u, node); return; }

    // (i·N + n)·D + t = ctrBase + n·D + t; the host guarantees (i + 1)·N·D ≤ 2^32
    let u = hash32(params.key ^ (params.ctrBase + base + t)) >> 8u;
    let last = h.edgeStart + h.edgeCount - 1u;
    var slot = h.edgeStart;
    loop {
      if (slot >= last || u < thresh[slot]) { break; }
      slot += 1u;
    }
    paths[base + t] = slot;
    t += 1u;

    let c = child[slot];
    if (c == NONE) { ends[n] = End(t, END_LEAF, 0u, node); return; }
    if (c >= params.nodeCount) { ends[n] = End(t, 0u, ${1}u, c); return; }
    if (nodes[c].kind != KIND_EXPANDED) { ends[n] = End(t, END_TERMINAL, 0u, node); return; }
    node = c;
  }
}
`;
