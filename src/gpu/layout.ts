/**
 * Byte layout and bounds of the GPU-resident tree snapshot (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3)
 *
 * These constants must agree with the WGSL structs NodeHeader (32 bytes) and EdgeRecord (20 bytes)
 * Every member is a 4-byte scalar, so WGSL alignment is 4 and the structs contain no implicit padding
 */

/** Sentinel for "no node" or "no edge" in u32 fields */
export const NONE = 0xffffffff;

export const NODE_HEADER_BYTES = 32;
export const NODE_HEADER_WORDS = NODE_HEADER_BYTES / 4;
/** Word offsets within a NodeHeader */
export const NODE = Object.freeze({
  edgeStart: 0,
  edgeCount: 1,
  kind: 2,
  visitSum: 3,
  parentNode: 4,
  parentEdgeLocal: 5,
  depth: 6,
  flags: 7,
});

export const EDGE_RECORD_BYTES = 20;
/** Byte offsets within an EdgeRecord */
export const EDGE = Object.freeze({
  prior: 0,
  totalValue: 4,
  visits: 8,
  child: 12,
  moveKey: 16,
});

export const NODE_KIND_EXPANDED = 0;
export const NODE_KIND_TERMINAL = 1;

/** Some edge has P > 0 while fround(P) is subnormal or 0, so the device may see a flushed prior */
export const FLAG_SUBNORMAL_PRIOR = 1;
/** Two edges have different f64 priors but equal fround priors */
export const FLAG_PRIOR_F32_COLLISION = 2;

/** Largest N and visit sum: keeps f32(N), 1 + f32(N), and table indices exact */
export const MAX_VISITS = 2 ** 24 - 1;
/** Largest edge count of one expanded node; chess has at most 218 legal moves */
export const MAX_EDGES_PER_NODE = 4096;
export const MAX_NODES = 2 ** 24;
/** Largest lookup-table length L, so C and S together take at most 8 MiB */
export const MAX_TABLE_LENGTH = 2 ** 20;
/** C32[n] · S32[n] must stay below this, so u ≤ C·S cannot overflow float32 */
export const TABLE_PRODUCT_LIMIT = 2 ** 120;
/** C32[n] must be at least this, so C stays normal and the §6 error model applies */
export const TABLE_COEFFICIENT_MIN = 2 ** -100;
/** The smallest normal float32 */
export const F32_MIN_NORMAL = 2 ** -126;
