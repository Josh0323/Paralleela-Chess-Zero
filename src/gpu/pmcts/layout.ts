// The PMCTS tree when it lives only on the GPU
// Node headers, child slots and thresholds use FlatTree's layout (src/pmcts/tree.ts), so the Phase B particle-selection kernel
// reads this tree unchanged; the per-node statistics and per-edge data below are what the CPU search keeps in PmctsNode

export { NODE_WORDS } from '../../pmcts/tree.js';

/** Per node, float32: v_φ(s) or the exact terminal value, the running mean v (Eq. 9), and M (Eq. 9) */
export const STAT_WORDS = 4;
export const STAT = Object.freeze({ rawValue: 0, v: 1, M: 2 });

/** Per edge slot: the move key (u32), then float32 bits of π_θ, log π_i (target) and log q̂ (the sampled proposal) */
export const EDGE_WORDS = 4;
export const EDGE_DATA = Object.freeze({ key: 0, prior: 1, logTarget: 2, logQuantized: 3 });

/** Stands for log 0 (−∞) in logTarget and logQuantized, where WGSL has no portable infinity */
export const LOG_ZERO = -3e38;
