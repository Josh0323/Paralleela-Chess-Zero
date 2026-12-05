// PMCTS v4 Table 2: proposal temperature η (Gumbel scale 0, so no Gumbel noise)
export const PMCTS_ETA = 1.5;
// PMCTS v4 Table 1: β = (c_visit + max_a M(s,a))·c_scale
export const PMCTS_C_VISIT = 50;
export const PMCTS_C_SCALE = 0.1;
// MCTX qtransforms.py: the smallest denominator of the min–max rescale
export const RESCALE_EPSILON = 1e-8;

/** Draws are u32 hashes >>> 8, in [0, 2^24) */
export const THRESHOLD_RESOLUTION = 16_777_216;
/** Most legal moves in any chess position */
export const MAX_EDGES_PER_NODE = 218;
export const DEFAULT_MAX_DEPTH = 128;

// The GPU tree's flat encoding
export const NO_CHILD = 0xffff_ffff;
export const KIND_EXPANDED = 0;
export const KIND_TERMINAL = 1;
export const END_LEAF = 0;
export const END_TERMINAL = 1;
