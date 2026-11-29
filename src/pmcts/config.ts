/**
 * Phase B constants (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §3, §5)
 *
 * Paper values: PMCTS v4 Table 1 (c_visit, c_scale) and Table 2 (η = 1.5, Gumbel scale 0, so no Gumbel noise is used)
 * The rescale ε is MCTX qtransforms.py:96 (reference code)
 */

/** PMCTS v4 Table 2: higher-entropy proposal temperature η */
export const PMCTS_ETA = 1.5;
/** PMCTS v4 Table 1: c_visit in β = (c_visit + max_a M(s,a))·c_scale */
export const PMCTS_C_VISIT = 50;
/** PMCTS v4 Table 1: c_scale */
export const PMCTS_C_SCALE = 0.1;
/** MCTX qtransforms.py:96: the minimum denominator of the min–max rescale */
export const RESCALE_EPSILON = 1e-8;

/** Integer sampling resolution R = 2^24 (§5.1); a draw u is hash32(…) >>> 8 ∈ [0, R) */
export const THRESHOLD_RESOLUTION = 16_777_216;
/** Most legal moves in any chess position; the per-node edge capacity of the flat tree (Project) */
export const MAX_EDGES_PER_NODE = 218;
/** Default per-particle path capacity D (§5.2) */
export const DEFAULT_MAX_DEPTH = 128;
/** Sentinel child index for an edge without a child */
export const NO_CHILD = 0xffff_ffff;

/** Node kinds in the flat encoding */
export const KIND_EXPANDED = 0;
export const KIND_TERMINAL = 1;

/** Particle end kinds (§2 step 2) */
export const END_LEAF = 0;
export const END_TERMINAL = 1;

/**
 * Internal ablation switches, used only by tests (the paper ablates its mechanisms in Fig. 3)
 *
 * Production searches use the defaults: η = PMCTS_ETA and retrospective reweighting on
 */
export interface PmctsAblation {
  readonly eta?: number;
  readonly retrospectiveReweighting?: boolean;
}
