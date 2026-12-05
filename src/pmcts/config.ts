// PMCTS v4 Table 2: proposal temperature η (Gumbel scale 0, so no Gumbel noise)
export const PMCTS_ETA = 1.5;
// PMCTS v4 Table 1: β = (c_visit + max_a M(s,a))·c_scale
export const PMCTS_C_VISIT = 50;
export const PMCTS_C_SCALE = 0.1;
// MCTX qtransforms.py: the smallest denominator of the min–max rescale
export const RESCALE_EPSILON = 1e-8;

/** Draws are u32 hashes >>> 8, in [0, 2^24) */
export const THRESHOLD_RESOLUTION = 16_777_216;
/** Particles per iteration, i.e. positions per network call */
export const PMCTS_PARTICLES = 16;
/** The longest particle path */
export const PMCTS_MAX_DEPTH = 64;
