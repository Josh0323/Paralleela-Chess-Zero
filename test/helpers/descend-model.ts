/**
 * A JavaScript model of the descent kernel (src/gpu/descend.wgsl.ts) for the recording mock device (test/helpers/mock-gpu.ts)
 *
 * It follows the kernel's control flow statement by statement and emulates every f32 operation with Math.fround (division is
 * correctly rounded here; WGSL allows 2.5 ULP, which the τ′ bound covers). It lets the host protocol of GpuBatchedMcts be
 * tested on the CPU. It makes no claim about the real kernel: G12–G16 compare the real kernel on real hardware.
 */

import { AMBIGUITY_BOUND, DESCEND_BINDINGS, DESCEND_STATUS, WALK_KIND } from '../../src/gpu/descend.wgsl.js';
import { EDGE, EDGE_RECORD_BYTES, NODE, NODE_HEADER_BYTES, NONE } from '../../src/gpu/layout.js';
import type { DispatchContext } from './mock-gpu.js';

const f = Math.fround;

export interface ModelOptions {
  /** Called before each step, for fault injection in host tests */
  readonly onStep?: (step: { walk: number; cursor: number; node: number }) => void;
}

export function descendModelDispatch(context: DispatchContext, options: ModelOptions = {}): void {
  const view = (binding: number) => {
    const data = context.bindings.get(binding)!.data;
    return new DataView(data.buffer, data.byteOffset, data.byteLength);
  };
  const nodes = view(DESCEND_BINDINGS.nodes);
  const edges = view(DESCEND_BINDINGS.edges);
  const tables = view(DESCEND_BINDINGS.tables);
  const vl = view(DESCEND_BINDINGS.vl);
  const params = view(DESCEND_BINDINGS.params);
  const walks = view(DESCEND_BINDINGS.walks);
  const paths = view(DESCEND_BINDINGS.paths);
  const status = view(DESCEND_BINDINGS.status);
  const diag = view(DESCEND_BINDINGS.diag);
  const DIAG = context.constants?.['DIAG'] === 1;

  const p = {
    nodeCount: params.getUint32(0, true),
    tableLength: params.getUint32(8, true),
    want: params.getUint32(12, true),
    maxDepth: params.getUint32(16, true),
    pathCapacity: params.getUint32(20, true),
    unvisitedValue: params.getFloat32(24, true),
    diagStride: params.getUint32(28, true),
    prefixLength: params.getUint32(32, true),
  };
  const node = (i: number, field: number) => nodes.getUint32(i * NODE_HEADER_BYTES + 4 * field, true);
  const edgeU = (s: number, off: number) => edges.getUint32(s * EDGE_RECORD_BYTES + off, true);
  const edgeF = (s: number, off: number) => edges.getFloat32(s * EDGE_RECORD_BYTES + off, true);
  const getVl = (s: number) => vl.getUint32(4 * s, true);
  const table = (i: number) => tables.getFloat32(4 * i, true);

  const c = { node: 0, depth: 0, walk: 0, cursor: 0, start: 0 };
  const stop = (code: number, failNode: number, failDetail: number) => {
    [code, c.walk, failNode, failDetail].forEach((w, k) => status.setUint32(4 * k, w >>> 0, true));
  };
  const better = (sa: number, pa: number, ka: number, ia: number, sb: number, pb: number, kb: number, ib: number) => {
    if (ib === NONE) return ia !== NONE;
    if (ia === NONE) return false;
    if (sa !== sb) return sa > sb;
    if (pa !== pb) return pa > pb;
    return ka < kb;
  };

  for (;;) {
    options.onStep?.({ walk: c.walk, cursor: c.cursor, node: c.node });
    if (c.cursor >= p.pathCapacity) return stop(DESCEND_STATUS.PATH_OVERFLOW, c.node, c.walk);
    if (c.node >= p.nodeCount) return stop(DESCEND_STATUS.INVALID_NODE, c.node, c.walk);
    if (node(c.node, NODE.kind) === 1) return stop(DESCEND_STATUS.TERMINAL, c.node, c.walk);
    const edgeCount = node(c.node, NODE.edgeCount);
    if (edgeCount === 0) return stop(DESCEND_STATUS.EMPTY_NODE, c.node, c.walk);
    const edgeStart = node(c.node, NODE.edgeStart);
    let nRaw = 0;
    let n = 0;
    for (let i = 0; i < edgeCount; i++) {
      nRaw += edgeU(edgeStart + i, EDGE.visits);
      n += edgeU(edgeStart + i, EDGE.visits) + getVl(edgeStart + i);
    }
    const inRange = n < p.tableLength;
    const ti = Math.min(n, p.tableLength - 1);
    const C = table(ti);
    const S = table(p.tableLength + ti);
    let bS = 0;
    let bP = 0;
    let bK = NONE;
    let bI = NONE;
    const scoreOf = (slot: number) => {
      const visits = edgeU(slot, EDGE.visits);
      const totalValue = edgeF(slot, EDGE.totalValue);
      const k = getVl(slot);
      const nv = visits + k;
      const nf = f(nv);
      const q = nv === 0 ? p.unvisitedValue : k === 0 ? f(totalValue / nf) : f(f(totalValue - f(k)) / nf);
      const u = f(C * f(f(edgeF(slot, EDGE.prior) * S) / f(1 + nf)));
      return { q, u, sc: f(q + u), k, visits, totalValue };
    };
    // §17.2 T̂, each f32 operation emulated in the kernel's order
    const bound = (r: ReturnType<typeof scoreOf>) => {
      let x = f(Math.abs(r.q) + r.u);
      if (r.k > 0) x = f(x + f(Math.abs(r.totalValue) / f(r.visits + r.k)));
      return f(f(x * AMBIGUITY_BOUND.rel) + f(AMBIGUITY_BOUND.abs + f(f(C * f(S + 2)) * AMBIGUITY_BOUND.absCS)));
    };
    for (let i = 0; i < edgeCount; i++) {
      const slot = edgeStart + i;
      const prior = edgeF(slot, EDGE.prior);
      const key = edgeU(slot, EDGE.moveKey);
      const { q, u, sc } = scoreOf(slot);
      if (DIAG) {
        const d = (c.cursor * p.diagStride + i) * 3 * 4;
        diag.setFloat32(d, q, true);
        diag.setFloat32(d + 4, u, true);
        diag.setFloat32(d + 8, sc, true);
      }
      if (better(sc, prior, key, i, bS, bP, bK, bI)) {
        bS = sc;
        bP = prior;
        bK = key;
        bI = i;
      }
    }
    const forced = c.cursor < p.prefixLength;
    let ambiguous = false;
    if (!forced && inRange) {
      const flags = node(c.node, NODE.flags);
      if (n === 0) ambiguous = flags !== 0;
      else {
        const g = scoreOf(edgeStart + bI);
        const tg = bound(g);
        const gPrior = edgeF(edgeStart + bI, EDGE.prior);
        for (let j = 0; j < edgeCount; j++) {
          if (j === bI) continue;
          const r = scoreOf(edgeStart + j);
          if (r.visits === 0 && g.visits === 0 && r.k === 0 && g.k === 0 && edgeF(edgeStart + j, EDGE.prior) === gPrior && flags === 0) continue;
          if (f(bS - r.sc) <= f(tg + bound(r))) ambiguous = true;
        }
      }
    }
    if (nRaw !== node(c.node, NODE.visitSum)) return stop(DESCEND_STATUS.VISIT_SUM_MISMATCH, c.node, nRaw);
    if (!inRange) return stop(DESCEND_STATUS.TABLE_RANGE, c.node, n);
    let slot: number;
    if (forced) {
      slot = paths.getUint32(4 * c.cursor, true);
      if (slot < edgeStart || slot >= edgeStart + edgeCount) return stop(DESCEND_STATUS.INVALID_NODE, c.node, slot);
    } else if (ambiguous) {
      return stop(DESCEND_STATUS.AMBIGUOUS, c.start, c.cursor - c.start);
    } else {
      slot = edgeStart + bI;
    }
    paths.setUint32(4 * c.cursor, slot, true);
    const child = edgeU(slot, EDGE.child);
    const len = c.cursor + 1 - c.start;
    const record = (kind: number) => [c.start, len, slot, kind].forEach((w, k) => walks.setUint32(c.walk * 16 + 4 * k, w, true));
    if (child === NONE) {
      if (getVl(slot) > 0) return stop(DESCEND_STATUS.COLLISION, c.start, len);
      record(WALK_KIND.LEAF);
      for (let q = c.start; q <= c.cursor; q++) {
        const s = paths.getUint32(4 * q, true);
        vl.setUint32(4 * s, getVl(s) + 1, true);
      }
      c.walk++;
      c.cursor++;
      c.start = c.cursor;
      c.node = 0;
      c.depth = 0;
      if (c.walk === p.want) return stop(DESCEND_STATUS.FULL, NONE, 0);
    } else if (child >= p.nodeCount) {
      return stop(DESCEND_STATUS.INVALID_NODE, child, slot);
    } else if (node(child, NODE.kind) === 1) {
      record(WALK_KIND.TERMINAL_CHILD);
      c.walk++;
      return stop(DESCEND_STATUS.TERMINAL_CHILD, NONE, 0);
    } else if (c.depth + 1 >= p.maxDepth) {
      return stop(DESCEND_STATUS.DEPTH_OVERFLOW, c.node, c.depth);
    } else {
      c.depth++;
      c.node = child;
      c.cursor++;
    }
  }
}
