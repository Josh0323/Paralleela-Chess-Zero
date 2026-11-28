/**
 * The WGSL batched descent kernel of Milestone 3 Phase A (docs/MILESTONE3_GPU_DESCENT_SPEC.md §4, §5.2, §11)
 *
 * One dispatch is one round: a single 256-thread workgroup gathers up to `want` root-to-leaf walks IN ORDER, each scored with
 * the virtual losses of the walks before it, exactly as BatchedMcts.#walk does. Parallelism is only across a node's edges,
 * with the Milestone 2 reductions; walks are never computed in parallel with each other.
 *
 * Per step, with k = vl[slot]: N′ = visits + k, W′ = totalValue − k, n′ = Σ N′ (Stage 1 applyVirtualLoss + parentVisitCount),
 * q = unvisitedValue exactly when N′ = 0, else W′ / N′ (with no subtraction when k = 0), u = C[n′] · ((P · S[n′]) / (1 + N′)),
 * and Milestone 2's strict order (larger score, larger prior, smaller key).
 *
 * Stops: an unexpanded leaf edge that already holds virtual loss → COLLISION (the walk is not recorded); a terminal child →
 * TERMINAL_CHILD (recorded, no virtual loss); want walks recorded → FULL. Only thread 0 writes storage, every vl update is
 * followed by storageBarrier(), and the tree and table bindings are read-only, so a round is deterministic.
 *
 * better() and the u and score expressions are textually identical to SELECT_WGSL (DSC-1); select.wgsl.ts is not modified.
 */

export const DESCEND_BINDINGS = Object.freeze({
  nodes: 0,
  edges: 1,
  tables: 2,
  vl: 3,
  params: 4,
  walks: 5,
  paths: 6,
  status: 7,
  diag: 8,
});

/** DescentStatus.code values (§11) */
export const DESCEND_STATUS = Object.freeze({
  FULL: 0,
  COLLISION: 1,
  TERMINAL_CHILD: 2,
  /** Revision 1 (§17.3): a non-forced step was numerically ambiguous; the host selects it on the CPU */
  AMBIGUOUS: 3,
  INVALID_NODE: 10,
  TERMINAL: 11,
  EMPTY_NODE: 12,
  VISIT_SUM_MISMATCH: 13,
  TABLE_RANGE: 14,
  DEPTH_OVERFLOW: 15,
  PATH_OVERFLOW: 16,
});

/** WalkRecord.kind values */
export const WALK_KIND = Object.freeze({ LEAF: 0, TERMINAL_CHILD: 1 });

export const DESCEND_ENTRY_POINT = 'main';
export const DESCEND_DIAG_OVERRIDE = 'DIAG';
export const DESCEND_WORKGROUP_SIZE = 256;
/** Revision 1: eight words, prefixLength and three pad words (§17.3) */
export const DESCEND_PARAMS_BYTES = 48;
export const WALK_RECORD_BYTES = 16;
export const DESCENT_STATUS_BYTES = 16;
export const DESCEND_DIAG_VALUES_PER_EDGE = 3;
/** wCheck (24 bytes), wCtl (24 bytes), six arrays of 256 four-byte values */
export const DESCEND_WORKGROUP_MEMORY_BYTES = 24 + 24 + 6 * DESCEND_WORKGROUP_SIZE * 4;
/** §17.2 constants of T̂ */
export const AMBIGUITY_BOUND = Object.freeze({ rel: 2 ** -20, abs: 2 ** -118, absCS: 2 ** -123 });
/** Storage buffers bound by the kernel (§3.3) */
export const DESCEND_STORAGE_BUFFERS = 8;
export const DESCEND_BINDING_COUNT = 9;

export const DESCEND_WGSL = /* wgsl */ `
struct NodeHeader {
  edgeStart: u32,
  edgeCount: u32,
  kind: u32,
  visitSum: u32,
  parentNode: u32,
  parentEdgeLocal: u32,
  depth: u32,
  flags: u32,
}

struct EdgeRecord {
  prior: f32,
  totalValue: f32,
  visits: u32,
  child: u32,
  moveKey: u32,
}

struct DescendParams {
  nodeCount: u32,
  edgeCount: u32,
  tableLength: u32,
  want: u32,
  maxDepth: u32,
  pathCapacity: u32,
  unvisitedValue: f32,
  diagStride: u32,
  prefixLength: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

struct WalkRecord {
  pathStart: u32,
  pathLength: u32,
  leafSlot: u32,
  kind: u32,
}

struct DescentStatus {
  code: u32,
  walksProduced: u32,
  failNode: u32,
  failDetail: u32,
}

@group(0) @binding(0) var<storage, read> nodes: array<NodeHeader>;
@group(0) @binding(1) var<storage, read> edges: array<EdgeRecord>;
@group(0) @binding(2) var<storage, read> tables: array<f32>;
@group(0) @binding(3) var<storage, read_write> vl: array<u32>;
@group(0) @binding(4) var<uniform> params: DescendParams;
@group(0) @binding(5) var<storage, read_write> walks: array<WalkRecord>;
@group(0) @binding(6) var<storage, read_write> paths: array<u32>;
@group(0) @binding(7) var<storage, read_write> status: array<DescentStatus>;
@group(0) @binding(8) var<storage, read_write> diag: array<f32>;

const WG: u32 = 256u;
const NONE: u32 = 0xFFFFFFFFu;
override DIAG: bool = false;

struct Check { status: u32, edgeStart: u32, edgeCount: u32, visitSum: u32, node: u32, flags: u32 }
// Loop control, written only by thread 0 and read by all through workgroupUniformLoad
struct Ctl { done: u32, node: u32, depth: u32, walk: u32, cursor: u32, start: u32 }
var<workgroup> wCheck: Check;
var<workgroup> wCtl: Ctl;
var<workgroup> wSum: array<u32, WG>;
var<workgroup> wSumVl: array<u32, WG>;
var<workgroup> wScore: array<f32, WG>;
var<workgroup> wPrior: array<f32, WG>;
var<workgroup> wKey: array<u32, WG>;
var<workgroup> wIdx: array<u32, WG>;

// Strict total order: larger score, then larger prior, then smaller key; NONE is lowest
fn better(sa: f32, pa: f32, ka: u32, ia: u32, sb: f32, pb: f32, kb: u32, ib: u32) -> bool {
  if (ib == NONE) { return ia != NONE; }
  if (ia == NONE) { return false; }
  if (sa != sb) { return sa > sb; }
  if (pa != pb) { return pa > pb; }
  return ka < kb;
}

struct Scored { q: f32, u: f32, sc: f32 }

// The §4 score of one edge with k virtual losses; both the argmax and the ambiguity pass use it, so both see the same values (A6)
fn scoreEdge(e: EdgeRecord, k: u32, C: f32, S: f32) -> Scored {
  let nv = e.visits + k;
  let nf = f32(nv);
  var q: f32;
  if (nv == 0u) { q = params.unvisitedValue; } else if (k == 0u) { q = e.totalValue / nf; } else { q = (e.totalValue - f32(k)) / nf; }
  let u = C * ((e.prior * S) / (1.0 + nf));
  let sc = q + u;
  return Scored(q, u, sc);
}

// §17.2: T̂ = ((|q| + u) + [k ≥ 1] |W| / N′) · 2^-20 + (2^-118 + (C · (S + 2)) · 2^-123), evaluated in this order
const TAU_REL: f32 = 0x1p-20f;
const TAU_ABS: f32 = 0x1p-118f;
const TAU_ABS_CS: f32 = 0x1p-123f;
fn ambiguityBound(e: EdgeRecord, k: u32, r: Scored, C: f32, S: f32) -> f32 {
  var x = abs(r.q) + r.u;
  if (k > 0u) { x = x + abs(e.totalValue) / f32(e.visits + k); }
  return x * TAU_REL + (TAU_ABS + (C * (S + 2.0)) * TAU_ABS_CS);
}

fn stop(c: ptr<function, Ctl>, code: u32, failNode: u32, failDetail: u32) {
  status[0] = DescentStatus(code, (*c).walk, failNode, failDetail);
  (*c).done = 1u;
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) { wCtl = Ctl(0u, 0u, 0u, 0u, 0u, 0u); }
  loop {
    let ctl = workgroupUniformLoad(&wCtl);            // a barrier; makes the loop state uniform
    if (ctl.done != 0u) { break; }

    // 1. The current node's header, checked by thread 0
    if (lid == 0u) {
      var c = Check(0u, 0u, 0u, 0u, ctl.node, 0u);
      if (ctl.cursor >= params.pathCapacity) { c.status = 16u; }
      else if (ctl.node >= params.nodeCount) { c.status = 10u; }
      else {
        let h = nodes[ctl.node];
        if (h.kind == 1u) { c.status = 11u; } else if (h.edgeCount == 0u) { c.status = 12u; }
        c.edgeStart = h.edgeStart; c.edgeCount = h.edgeCount; c.visitSum = h.visitSum; c.flags = h.flags;
      }
      wCheck = c;
    }
    let chk = workgroupUniformLoad(&wCheck);
    if (chk.status != 0u) {
      if (lid == 0u) { var c = ctl; stop(&c, chk.status, chk.node, ctl.walk); wCtl = c; }
      storageBarrier();
      continue;
    }

    // 2. n = Σ N (checked against visitSum) and n′ = Σ (N + k), exact u32 sums
    var s = 0u;
    var sv = 0u;
    for (var i = lid; i < chk.edgeCount; i += WG) {
      let slot = chk.edgeStart + i;
      s += edges[slot].visits;
      sv += edges[slot].visits + vl[slot];
    }
    wSum[lid] = s;
    wSumVl[lid] = sv;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st /= 2u) {
      if (lid < st) { wSum[lid] += wSum[lid + st]; wSumVl[lid] += wSumVl[lid + st]; }
      workgroupBarrier();
    }
    let nRaw = wSum[0];
    let n = wSumVl[0];
    let inRange = n < params.tableLength;
    let ti = min(n, params.tableLength - 1u);
    let C = tables[ti];
    let S = tables[params.tableLength + ti];

    // 3. Virtual-loss-adjusted scores and the strict-order argmax
    var bS = 0.0; var bP = 0.0; var bK = NONE; var bI = NONE;
    for (var i = lid; i < chk.edgeCount; i += WG) {
      let slot = chk.edgeStart + i;
      let e = edges[slot];
      let k = vl[slot];
      let r = scoreEdge(e, k, C, S);
      let sc = r.sc;
      if (DIAG) { let d = (ctl.cursor * params.diagStride + i) * 3u; diag[d] = r.q; diag[d + 1u] = r.u; diag[d + 2u] = sc; }
      if (better(sc, e.prior, e.moveKey, i, bS, bP, bK, bI)) { bS = sc; bP = e.prior; bK = e.moveKey; bI = i; }
    }
    wScore[lid] = bS; wPrior[lid] = bP; wKey[lid] = bK; wIdx[lid] = bI;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st /= 2u) {
      if (lid < st && better(wScore[lid + st], wPrior[lid + st], wKey[lid + st], wIdx[lid + st],
                             wScore[lid], wPrior[lid], wKey[lid], wIdx[lid])) {
        wScore[lid] = wScore[lid + st]; wPrior[lid] = wPrior[lid + st];
        wKey[lid] = wKey[lid + st]; wIdx[lid] = wIdx[lid + st];
      }
      workgroupBarrier();
    }

    // 4. §17.2 ambiguity test, at non-forced steps only: is the f32 pick g certainly the f64 oracle's pick?
    let forced = ctl.cursor < params.prefixLength;
    var amb = 0u;
    if (!forced && inRange) {
      if (n == 0u) {
        if (chk.flags != 0u) { amb = 1u; }
      } else {
        let gi = wIdx[0];
        let ge = edges[chk.edgeStart + gi];
        let gk = vl[chk.edgeStart + gi];
        let sg = wScore[0];
        let tg = ambiguityBound(ge, gk, scoreEdge(ge, gk, C, S), C, S);
        for (var j = lid; j < chk.edgeCount; j += WG) {
          if (j == gi) { continue; }
          let sj = chk.edgeStart + j;
          let ej = edges[sj];
          let kj = vl[sj];
          // Safely tied (§17.2): identical f64 inputs, so the oracle breaks the tie by key exactly as the kernel did
          if (ej.visits == 0u && ge.visits == 0u && kj == 0u && gk == 0u && ej.prior == ge.prior && chk.flags == 0u) { continue; }
          let rj = scoreEdge(ej, kj, C, S);
          if (sg - rj.sc <= tg + ambiguityBound(ej, kj, rj, C, S)) { amb = 1u; }
        }
      }
    }
    wSum[lid] = amb;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st /= 2u) {
      if (lid < st) { wSum[lid] = max(wSum[lid], wSum[lid + st]); }
      workgroupBarrier();
    }
    let ambiguous = wSum[0] != 0u;

    // 5. Thread 0 records the step and advances the walk
    if (lid == 0u) {
      var c = ctl;
      var slot = NONE;
      if (nRaw != chk.visitSum) { stop(&c, 13u, chk.node, nRaw); }
      else if (!inRange) { stop(&c, 14u, chk.node, n); }
      else if (ctl.cursor < params.prefixLength) {
        let forcedSlot = paths[c.cursor];
        if (forcedSlot < chk.edgeStart || forcedSlot >= chk.edgeStart + chk.edgeCount) { stop(&c, 10u, chk.node, forcedSlot); }
        else { slot = forcedSlot; }
      }
      else if (ambiguous) { stop(&c, 3u, c.start, c.cursor - c.start); }
      else { slot = chk.edgeStart + wIdx[0]; }
      if (slot != NONE) {
        paths[c.cursor] = slot;
        let child = edges[slot].child;
        let len = c.cursor + 1u - c.start;
        if (child == NONE) {
          if (vl[slot] > 0u) { stop(&c, 1u, c.start, len); }
          else {
            walks[c.walk] = WalkRecord(c.start, len, slot, 0u);
            for (var p = c.start; p <= c.cursor; p++) { let sl = paths[p]; vl[sl] = vl[sl] + 1u; }
            c.walk += 1u;
            c.cursor += 1u;
            c.start = c.cursor;
            c.node = 0u;
            c.depth = 0u;
            if (c.walk == params.want) { stop(&c, 0u, NONE, 0u); }
          }
        } else if (child >= params.nodeCount) { stop(&c, 10u, child, slot); }
        else if (nodes[child].kind == 1u) {
          walks[c.walk] = WalkRecord(c.start, len, slot, 1u);
          c.walk += 1u;
          stop(&c, 2u, NONE, 0u);
        } else if (c.depth + 1u >= params.maxDepth) { stop(&c, 15u, chk.node, c.depth); }
        else {
          c.depth += 1u;
          c.node = child;
          c.cursor += 1u;
        }
      }
      wCtl = c;
    }
    storageBarrier();
  }
}
`;
