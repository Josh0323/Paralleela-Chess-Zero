/**
 * The WGSL batched PUCT selection kernel (docs/MILESTONE2_GPU_SELECTION_SPEC.md §4–§5)
 *
 * One workgroup serves one request: it selects the best outgoing edge of one node of an immutable snapshot
 * Requests share nothing, so a dispatch of many workgroups processes a batch in parallel without synchronization between requests
 *
 * The CPU semantics of src/search/select.ts are kept exactly:
 * - n = Σ_b N(s,b) is an exact u32 sum of completed visits, never 1 + Σ N
 * - q = unvisitedValue when N = 0, else W / N
 * - u = C[n] · ((P · S[n]) / (1 + N)), with C and S read from CPU-generated tables, so both exploration schedules are the CPU's
 * - the argmax is a strict total order: larger score, then larger prior, then smaller move key (= smaller MoveId, §3.4)
 *
 * The snapshot bindings (nodes, edges, tables) are read-only and the kernel uses no atomics
 * Request r writes only results[r] and, with DIAG, its own range of diag
 *
 * The text from `const WG` to the end is the normative kernel in §5 of the specification, and a test checks that they agree
 */

/** Binding numbers within group 0, as in §3.2 */
export const SELECT_BINDINGS = Object.freeze({
  nodes: 0,
  edges: 1,
  tables: 2,
  requests: 3,
  params: 4,
  diag: 5,
  results: 6,
});

/** SelectResult.status codes, as in §4 */
export const SELECT_STATUS = Object.freeze({
  OK: 0,
  INVALID_NODE: 1,
  TERMINAL_NODE: 2,
  EMPTY_NODE: 3,
  VISIT_SUM_MISMATCH: 4,
  TABLE_RANGE: 5,
});

export const SELECT_ENTRY_POINT = 'main';
/** Name of the boolean pipeline-override constant that enables the diagnostic writes */
export const SELECT_DIAG_OVERRIDE = 'DIAG';
export const SELECT_WORKGROUP_SIZE = 256;
export const PARAMS_BYTES = 32;
export const SELECT_RESULT_BYTES = 32;
/** q, u, and score for each (request, edge) when diagnostics are on */
export const DIAG_VALUES_PER_EDGE = 3;
/** wCheck (16 bytes) plus five arrays of 256 four-byte values */
export const SELECT_WORKGROUP_MEMORY_BYTES = 16 + 5 * SELECT_WORKGROUP_SIZE * 4;

export const SELECT_WGSL = /* wgsl */ `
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

struct Params {
  nodeCount: u32,
  tableLength: u32,
  requestCount: u32,
  gridWidth: u32,
  unvisitedValue: f32,
  diagStride: u32,
  _pad0: u32,
  _pad1: u32,
}

struct SelectResult {
  status: u32,
  localIndex: u32,
  edgeSlot: u32,
  child: u32,
  parentVisits: u32,
  moveKey: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<storage, read> nodes: array<NodeHeader>;
@group(0) @binding(1) var<storage, read> edges: array<EdgeRecord>;
@group(0) @binding(2) var<storage, read> tables: array<f32>;
@group(0) @binding(3) var<storage, read> requests: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read_write> diag: array<f32>;
@group(0) @binding(6) var<storage, read_write> results: array<SelectResult>;

const WG: u32 = 256u;
const NONE: u32 = 0xFFFFFFFFu;
override DIAG: bool = false;

struct Check { status: u32, edgeStart: u32, edgeCount: u32, visitSum: u32 }
var<workgroup> wCheck: Check;
var<workgroup> wSum: array<u32, WG>;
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

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r = wg.y * params.gridWidth + wg.x;            // built-ins and a uniform only: workgroup-uniform
  if (r >= params.requestCount) { return; }
  if (lid == 0u) {
    var c = Check(0u, 0u, 0u, 0u);
    let ni = requests[r];
    if (ni >= params.nodeCount) { c.status = 1u; }
    else {
      let h = nodes[ni];
      if (h.kind == 1u) { c.status = 2u; } else if (h.edgeCount == 0u) { c.status = 3u; }
      c.edgeStart = h.edgeStart; c.edgeCount = h.edgeCount; c.visitSum = h.visitSum;
    }
    wCheck = c;
  }
  let chk = workgroupUniformLoad(&wCheck);          // a barrier; makes the header uniform for control flow
  if (chk.status != 0u) {
    if (lid == 0u) { results[r] = SelectResult(chk.status, NONE, NONE, NONE, 0u, NONE, 0u, 0u); }
    return;
  }
  var s = 0u;                                       // exact Σ N; no overflow since Σ ≤ 2^24 − 1
  for (var i = lid; i < chk.edgeCount; i += WG) { s += edges[chk.edgeStart + i].visits; }
  wSum[lid] = s;
  workgroupBarrier();
  for (var st = WG / 2u; st > 0u; st /= 2u) {
    if (lid < st) { wSum[lid] += wSum[lid + st]; }
    workgroupBarrier();
  }
  let n = wSum[0];
  let inRange = n < params.tableLength;
  let ti = min(n, params.tableLength - 1u);
  let C = tables[ti];
  let S = tables[params.tableLength + ti];
  var bS = 0.0; var bP = 0.0; var bK = NONE; var bI = NONE;
  for (var i = lid; i < chk.edgeCount; i += WG) {
    let e = edges[chk.edgeStart + i];
    let nf = f32(e.visits);
    var q: f32;
    if (e.visits == 0u) { q = params.unvisitedValue; } else { q = e.totalValue / nf; }
    let u = C * ((e.prior * S) / (1.0 + nf));
    let sc = q + u;
    if (DIAG) { let d = (r * params.diagStride + i) * 3u; diag[d] = q; diag[d + 1u] = u; diag[d + 2u] = sc; }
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
  if (lid == 0u) {
    var status = 0u;
    if (n != chk.visitSum) { status = 4u; } else if (!inRange) { status = 5u; }
    let slot = chk.edgeStart + wIdx[0];
    results[r] = SelectResult(status, wIdx[0], slot, edges[slot].child, n, wKey[0], 0u, 0u);
  }
}
`;
