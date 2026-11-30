// PMCTS v4 Algorithm 2 on the GPU, kernel by kernel, mirroring src/pmcts in float32 where the CPU uses float64
// Appended to the chess and lc0 kernels, whose functions expansion and evaluation use; same single-exit style (see rules.wgsl.ts)

import { NO_CHILD, PMCTS_C_SCALE, PMCTS_C_VISIT, RESCALE_EPSILON, THRESHOLD_RESOLUTION } from '../../pmcts/config.js';
import { LC0_WGSL } from '../chess/lc0.wgsl.js';
import { RULES_WORKGROUP_SIZE } from '../chess/rules.wgsl.js';
import { EDGE_DATA, EDGE_WORDS, LOG_ZERO, NODE_WORDS, STAT, STAT_WORDS } from './layout.js';

export const PMCTS_BINDINGS = Object.freeze({ treeNodes: 12, treeChild: 13, treeThresh: 14, stats: 15, edgeData: 16, nodeList: 17 });

export const PMCTS_WGSL =
  LC0_WGSL +
  /* wgsl */ `
const NODE_WORDS: u32 = ${NODE_WORDS}u;
const STAT_WORDS: u32 = ${STAT_WORDS}u;
const EDGE_WORDS: u32 = ${EDGE_WORDS}u;
const NO_CHILD: u32 = ${NO_CHILD}u;
const R: u32 = ${THRESHOLD_RESOLUTION}u;
const LOG_ZERO: f32 = ${LOG_ZERO};
const C_VISIT: f32 = ${PMCTS_C_VISIT};
const C_SCALE: f32 = ${PMCTS_C_SCALE};
const RESCALE_EPSILON: f32 = ${RESCALE_EPSILON};

@group(0) @binding(12) var<storage, read> tree_nodes: array<u32>;
@group(0) @binding(13) var<storage, read> tree_child: array<u32>;
@group(0) @binding(14) var<storage, read_write> tree_thresh: array<u32>;
@group(0) @binding(15) var<storage, read_write> stats: array<f32>;
@group(0) @binding(16) var<storage, read_write> edge_data: array<u32>;
@group(0) @binding(17) var<storage, read> node_list: array<u32>;

fn edge_prior(slot: u32) -> f32 {
  return bitcast<f32>(edge_data[slot * EDGE_WORDS + ${EDGE_DATA.prior}u]);
}

fn node_v(node: u32) -> f32 {
  return stats[node * STAT_WORDS + ${STAT.v}u];
}

fn node_m(node: u32) -> f32 {
  return stats[node * STAT_WORDS + ${STAT.M}u];
}

// q(s, a) = −v(child): a child is always one ply on, so the other side is to move there (B1)
fn completed_q(slot: u32, v_mix: f32) -> f32 {
  let c = tree_child[slot];
  return select(v_mix, -node_v(c), c != NO_CHILD);
}

// Math.round for 0 ≤ x ≤ 2^24: from 2^23 up a float32 is already a whole number, and x + 0.5 could round to the next one
fn round_half_up(x: f32) -> u32 {
  return u32(select(floor(x + 0.5), x, x >= 8388608.0));
}

struct Policy {
  start: u32,
  count: u32,
  v_mix: f32,
  low: f32,
  range: f32,
  beta: f32,
  z: f32,
  z_proposal: f32,
  positives: u32,
  last_positive: u32,
}

fn policy_logit(p: Policy, slot: u32) -> f32 {
  return log(edge_prior(slot)) + p.beta * ((completed_q(slot, p.v_mix) - p.low) / p.range);
}

// nodePolicy() with the softmax normalizers, for the node's current children (src/pmcts/policy.ts)
fn node_policy(node: u32, eta: f32) -> Policy {
  var p: Policy;
  p.start = tree_nodes[node * NODE_WORDS];
  p.count = tree_nodes[node * NODE_WORDS + 1u];
  let raw = stats[node * STAT_WORDS + ${STAT.rawValue}u];

  var visits = 0.0;
  var prior_sum = 0.0;
  var prior_q = 0.0;
  var max_visits = 0.0;
  for (var a = 0u; a < p.count; a++) {
    let slot = p.start + a;
    let c = tree_child[slot];
    if (c != NO_CHILD) {
      let prior = edge_prior(slot);
      visits += node_m(c);
      prior_sum += prior;
      prior_q += prior * -node_v(c);
      max_visits = max(max_visits, node_m(c));
    }
  }
  p.v_mix = select((raw + visits * (prior_q / prior_sum)) / (visits + 1.0), raw, visits == 0.0);

  var low = 3.0e38;
  var high = -3.0e38;
  for (var a = 0u; a < p.count; a++) {
    let q = completed_q(p.start + a, p.v_mix);
    low = min(low, q);
    high = max(high, q);
  }
  p.low = low;
  p.range = max(high - low, RESCALE_EPSILON);
  p.beta = (C_VISIT + max_visits) * C_SCALE;

  var top = -3.0e38;
  var top_proposal = -3.0e38;
  p.positives = 0u;
  p.last_positive = 0u;
  for (var a = 0u; a < p.count; a++) {
    if (edge_prior(p.start + a) > 0.0) {
      let l = policy_logit(p, p.start + a);
      top = max(top, l);
      top_proposal = max(top_proposal, l / eta);
      p.positives++;
      p.last_positive = a;
    }
  }
  var sum = 0.0;
  var sum_proposal = 0.0;
  for (var a = 0u; a < p.count; a++) {
    if (edge_prior(p.start + a) > 0.0) {
      let l = policy_logit(p, p.start + a);
      sum += exp(l - top);
      sum_proposal += exp(l / eta - top_proposal);
    }
  }
  p.z = top + log(sum);
  p.z_proposal = top_proposal + log(sum_proposal);
  return p;
}

// log π_i(a|s) for one edge, LOG_ZERO when π_θ(a|s) = 0
fn log_target(p: Policy, slot: u32) -> f32 {
  return select(LOG_ZERO, policy_logit(p, slot) - p.z, edge_prior(slot) > 0.0);
}

// One invocation per listed node: log π_i, the integer thresholds and log q̂ of every edge (#refreshSnapshot, quantizeProposal)
// params.pad holds η as float32 bits
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn refresh_policies(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.count) { return; }
  let node = node_list[gid.x];
  let eta = bitcast<f32>(params.pad);
  let p = node_policy(node, eta);
  var cumulative = 0.0;
  var previous = 0u;
  var seen = 0u;
  for (var a = 0u; a < p.count; a++) {
    let slot = p.start + a;
    var t = previous;
    var log_t = LOG_ZERO;
    if (edge_prior(slot) > 0.0) {
      seen++;
      let l = policy_logit(p, slot);
      log_t = l - p.z;
      cumulative += exp(l / eta - p.z_proposal);
      if (a == p.last_positive) {
        t = R;
      } else {
        t = min(max(round_half_up(cumulative * f32(R)), previous + 1u), R - (p.positives - seen));
      }
    }
    let mass = t - previous;
    tree_thresh[slot] = t;
    edge_data[slot * EDGE_WORDS + ${EDGE_DATA.logTarget}u] = bitcast<u32>(log_t);
    edge_data[slot * EDGE_WORDS + ${EDGE_DATA.logQuantized}u] = bitcast<u32>(select(LOG_ZERO, log(f32(mass) / f32(R)), mass != 0u));
    previous = t;
  }
}
`;
