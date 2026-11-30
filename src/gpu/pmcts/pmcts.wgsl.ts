// PMCTS v4 Algorithm 2 on the GPU, kernel by kernel, mirroring src/pmcts/particle.ts in float32 where the CPU uses float64
// Appended to the chess and lc0 kernels, whose functions expansion and evaluation use; same single-exit style (see rules.wgsl.ts)
// The batch buffer carries the counts between kernels, so the host never reads them back during a search

import { NO_CHILD, PMCTS_C_SCALE, PMCTS_C_VISIT, RESCALE_EPSILON, THRESHOLD_RESOLUTION } from '../../pmcts/config.js';
import { LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import { LC0_WGSL } from '../chess/lc0.wgsl.js';
import { MAX_MOVES, MOVE_LIST_WORDS, POSITION_WORDS } from '../chess/layout.js';
import { RULES_WORKGROUP_SIZE } from '../chess/rules.wgsl.js';
import { BATCH, EDGE_DATA, EDGE_WORDS, LOG_ZERO, NODE_WORDS, PARTICLE_WORDS, STAT, STAT_WORDS } from './layout.js';

export const PMCTS_BINDINGS = Object.freeze({
  treeNodes: 12,
  treeChild: 13,
  treeThresh: 14,
  stats: 15,
  edgeData: 16,
  nodeList: 17,
  batch: 18,
  selPaths: 19,
  selEnds: 20,
  wdl: 21,
  fakeLogits: 22,
  fakeWdl: 23,
});

/** Kernels that run as one workgroup, one invocation per particle */
export const PMCTS_PARTICLE_LIMIT = 256;

export const PMCTS_WGSL =
  LC0_WGSL +
  /* wgsl */ `
const NODE_WORDS: u32 = ${NODE_WORDS}u;
const STAT_WORDS: u32 = ${STAT_WORDS}u;
const EDGE_WORDS: u32 = ${EDGE_WORDS}u;
const PARTICLE_WORDS: u32 = ${PARTICLE_WORDS}u;
const NO_CHILD: u32 = ${NO_CHILD}u;
const R: u32 = ${THRESHOLD_RESOLUTION}u;
const LOG_ZERO: f32 = ${LOG_ZERO};
const C_VISIT: f32 = ${PMCTS_C_VISIT};
const C_SCALE: f32 = ${PMCTS_C_SCALE};
const RESCALE_EPSILON: f32 = ${RESCALE_EPSILON};
const INPUT_SIZE: u32 = ${LC0_INPUT_SIZE}u;
const POLICY_SIZE: u32 = ${LC0_POLICY_SIZE}u;
const KIND_EXPANDED: u32 = 0u;
const KIND_TERMINAL: u32 = 1u;
const LIMIT: u32 = ${PMCTS_PARTICLE_LIMIT}u;

const B_NODES: u32 = ${BATCH.nodeCount}u;
const B_EDGES: u32 = ${BATCH.edgeCount}u;
const B_NEW: u32 = ${BATCH.newCount}u;
const B_ERRORS: u32 = ${BATCH.errors}u;
const B_NODE_CAPACITY: u32 = ${BATCH.nodeCapacity}u;
const B_EDGE_CAPACITY: u32 = ${BATCH.edgeCapacity}u;
const B_DEPTH: u32 = ${BATCH.maxDepth}u;
const B_FIRST_NEW: u32 = ${BATCH.firstNew}u;
const B_EXPAND: u32 = ${BATCH.expand}u;

@group(0) @binding(12) var<storage, read_write> tree_nodes: array<u32>;
@group(0) @binding(13) var<storage, read_write> tree_child: array<u32>;
@group(0) @binding(14) var<storage, read_write> tree_thresh: array<u32>;
@group(0) @binding(15) var<storage, read_write> stats: array<f32>;
@group(0) @binding(16) var<storage, read_write> edge_data: array<u32>;
@group(0) @binding(17) var<storage, read> node_list: array<u32>;
@group(0) @binding(18) var<storage, read_write> batch: array<u32>;
@group(0) @binding(19) var<storage, read> sel_paths: array<u32>;
@group(0) @binding(20) var<storage, read> sel_ends: array<u32>;
@group(0) @binding(21) var<storage, read> wdl: array<f32>;
@group(0) @binding(22) var<storage, read_write> fake_logits: array<f32>;
@group(0) @binding(23) var<storage, read_write> fake_wdl: array<f32>;

fn edge_prior(slot: u32) -> f32 {
  return bitcast<f32>(edge_data[slot * EDGE_WORDS + ${EDGE_DATA.prior}u]);
}

fn edge_log_target(slot: u32) -> f32 {
  return bitcast<f32>(edge_data[slot * EDGE_WORDS + ${EDGE_DATA.logTarget}u]);
}

fn edge_log_quantized(slot: u32) -> f32 {
  return bitcast<f32>(edge_data[slot * EDGE_WORDS + ${EDGE_DATA.logQuantized}u]);
}

fn node_raw(node: u32) -> f32 {
  return stats[node * STAT_WORDS + ${STAT.rawValue}u];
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
  let raw = node_raw(node);

  // Eq. 46 rearranged so that equal values stay exactly equal in float32: the rescale below divides differences by
  // RESCALE_EPSILON = 1e-8, so a rounding error in v_mix on a tie would otherwise become a full β-sized policy change
  var visits = 0.0;
  var prior_sum = 0.0;
  var prior_dq = 0.0;
  var max_visits = 0.0;
  var reference_q = 0.0;
  var have_reference = false;
  for (var a = 0u; a < p.count; a++) {
    let slot = p.start + a;
    let c = tree_child[slot];
    if (c != NO_CHILD) {
      let prior = edge_prior(slot);
      let q = -node_v(c);
      if (!have_reference) {
        reference_q = q;
        have_reference = true;
      }
      visits += node_m(c);
      prior_sum += prior;
      prior_dq += prior * (q - reference_q);
      max_visits = max(max_visits, node_m(c));
    }
  }
  let q_bar = reference_q + prior_dq / prior_sum;
  p.v_mix = select(raw + (visits * (q_bar - raw)) / (visits + 1.0), raw, visits == 0.0);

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

// #refreshSnapshot: log π_i, the integer thresholds and log q̂ of every edge of the node (quantizeProposal)
fn refresh_node(node: u32, eta: f32) {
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

// One invocation per listed node; params.pad holds η as float32 bits
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn refresh_policies(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.count) { return; }
  refresh_node(node_list[gid.x], bitcast<f32>(params.pad));
}

// One invocation per node of the capacity: refreshes and clears the nodes that backup or expansion flagged
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn refresh_flagged(@builtin(global_invocation_id) gid: vec3<u32>) {
  let node = gid.x;
  if (node >= batch[B_NODES]) { return; }
  if (tree_nodes[node * NODE_WORDS + 3u] != 0u) {
    refresh_node(node, bitcast<f32>(params.pad));
    tree_nodes[node * NODE_WORDS + 3u] = 0u;
  }
}

// Particle records in the batch buffer, after the expansion list
fn particle_base(n: u32) -> u32 {
  return B_EXPAND + 2u * params.count + n * PARTICLE_WORDS;
}

var<workgroup> wg_slot: array<u32, ${PMCTS_PARTICLE_LIMIT}>;
var<workgroup> wg_flag: array<u32, ${PMCTS_PARTICLE_LIMIT}>;
var<workgroup> wg_value: array<f32, ${PMCTS_PARTICLE_LIMIT}>;

// Steps 4–6 and 8's bookkeeping (#readSelection, leafSlots): each particle's final slot and Eq. 7 log-weight, then the
// distinct leaf slots in ascending order, which become the new nodes firstNew, firstNew + 1, … in that order
@compute @workgroup_size(${PMCTS_PARTICLE_LIMIT})
fn prepare_batch(@builtin(local_invocation_id) lid: vec3<u32>) {
  let n = lid.x;
  let live = n < params.count;
  let depth = batch[B_DEPTH];
  let first_new = batch[B_NODES];
  var final_slot = NO_CHILD;
  var parent = 0u;
  var leaf = false;
  var log_weight = 0.0;
  var bad = 0u;
  if (live) {
    let length = sel_ends[n * 4u];
    leaf = sel_ends[n * 4u + 1u] == 0u;
    parent = sel_ends[n * 4u + 3u];
    if (sel_ends[n * 4u + 2u] != 0u || length == 0u || length > depth) {
      bad = 1u;
    } else {
      final_slot = sel_paths[n * depth + length - 1u];
      for (var t = 0u; t < length; t++) {
        let slot = sel_paths[n * depth + t];
        log_weight += edge_log_target(slot) - edge_log_quantized(slot);
      }
    }
  }
  wg_slot[n] = select(NO_CHILD, final_slot, live && leaf && bad == 0u);
  workgroupBarrier();
  var first = wg_slot[n] != NO_CHILD;
  for (var m = 0u; m < n; m++) {
    if (wg_slot[m] == wg_slot[n]) { first = false; }
  }
  wg_flag[n] = select(0u, 1u, first);
  workgroupBarrier();
  var rank = 0u;
  var distinct = 0u;
  for (var m = 0u; m < params.count; m++) {
    if (wg_flag[m] == 1u) {
      distinct++;
      if (wg_slot[m] < final_slot) { rank++; }
    }
  }
  if (live) {
    if (first) {
      batch[B_EXPAND + 2u * rank] = parent;
      batch[B_EXPAND + 2u * rank + 1u] = final_slot;
    }
    let base = particle_base(n);
    batch[base] = final_slot;
    batch[base + 1u] = select(tree_child[min(final_slot, batch[B_EDGE_CAPACITY] - 1u)], first_new + rank, leaf);
    batch[base + 2u] = select(1u, 0u, leaf);
    batch[base + 3u] = bitcast<u32>(log_weight);
  }
  workgroupBarrier();
  wg_flag[n] = bad;
  workgroupBarrier();
  if (n == 0u) {
    var errors = batch[B_ERRORS];
    for (var m = 0u; m < params.count; m++) { errors |= wg_flag[m]; }
    if (first_new + distinct > batch[B_NODE_CAPACITY]) { errors |= 2u; }
    batch[B_ERRORS] = errors;
    batch[B_NEW] = select(distinct, 0u, errors != 0u);
    batch[B_FIRST_NEW] = first_new;
  }
}

// One invocation per new node: its position, written to the staging buffer bound as children
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn make_children(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= batch[B_NEW] || r >= params.count) { return; }
  let parent = batch[B_EXPAND + 2u * r];
  let slot = batch[B_EXPAND + 2u * r + 1u];
  load_position(parent * RECORD);
  make_child(r * RECORD, parent, edge_data[slot * EDGE_WORDS + ${EDGE_DATA.key}u]);
}

// Copies the staged positions (bound as positions) into the tree's position buffer (bound as children)
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn place_children(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= batch[B_NEW] || r >= params.count) { return; }
  let to = (batch[B_FIRST_NEW] + r) * RECORD;
  for (var w = 0u; w < RECORD; w++) {
    children[to + w] = positions[r * RECORD + w];
  }
}

var<workgroup> wg_edges: array<u32, ${PMCTS_PARTICLE_LIMIT}>;
var<workgroup> wg_eval: array<u32, ${PMCTS_PARTICLE_LIMIT}>;

// #append for every new node, in creation order: legal moves, status, edges after the tree's last one, and the evaluation
// targets (non-terminal new nodes in creation order, then padding with the root up to params.count; targets[count] = how many)
@compute @workgroup_size(${PMCTS_PARTICLE_LIMIT})
fn finish_expansion(@builtin(local_invocation_id) lid: vec3<u32>) {
  let r = lid.x;
  let new_count = batch[B_NEW];
  let first_new = batch[B_FIRST_NEW];
  let edge_count = batch[B_EDGES];
  let live = r < new_count;
  let node = first_new + r;
  var edges = 0u;
  var terminal = false;
  var terminal_value = 0.0;
  if (live) {
    load_position(node * RECORD);
    let generated = generate(r * MOVE_LIST);
    let legal = min(generated.count, MAX_MOVES);
    sort_move_keys(r * MOVE_LIST, legal);
    let check = is_attacked(find_king(turn), turn ^ BLACK, NO_TRIAL);
    terminal = legal == 0u || insufficient_material() || threefold(node) || halfmoves >= 100u;
    terminal_value = select(0.0, -1.0, legal == 0u && check);
    edges = select(legal, 0u, terminal);
  }
  wg_edges[r] = edges;
  wg_eval[r] = select(0u, 1u, live && !terminal);
  workgroupBarrier();
  var edge_start = edge_count;
  var eval_index = 0u;
  var total_edges = 0u;
  var evaluations = 0u;
  for (var m = 0u; m < params.count; m++) {
    if (m < r) {
      edge_start += wg_edges[m];
      eval_index += wg_eval[m];
    }
    total_edges += wg_edges[m];
    evaluations += wg_eval[m];
  }
  let fits = edge_count + total_edges <= batch[B_EDGE_CAPACITY];
  if (live && fits) {
    tree_nodes[node * NODE_WORDS] = edge_start;
    tree_nodes[node * NODE_WORDS + 1u] = edges;
    tree_nodes[node * NODE_WORDS + 2u] = select(KIND_EXPANDED, KIND_TERMINAL, terminal);
    // A new expanded node gets its first snapshot once it has priors (refresh_flagged)
    tree_nodes[node * NODE_WORDS + 3u] = select(1u, 0u, terminal);
    for (var a = 0u; a < edges; a++) {
      let slot = edge_start + a;
      tree_child[slot] = NO_CHILD;
      edge_data[slot * EDGE_WORDS] = moves[r * MOVE_LIST + 2u + a];
      edge_data[slot * EDGE_WORDS + 1u] = 0u;
      edge_data[slot * EDGE_WORDS + 2u] = 0u;
      edge_data[slot * EDGE_WORDS + 3u] = 0u;
    }
    stats[node * STAT_WORDS + ${STAT.rawValue}u] = terminal_value;
    stats[node * STAT_WORDS + ${STAT.v}u] = terminal_value;
    stats[node * STAT_WORDS + ${STAT.M}u] = 1.0;
    tree_child[batch[B_EXPAND + 2u * r + 1u]] = node;
    if (!terminal) { targets[eval_index] = node; }
  }
  if (r >= evaluations && r < params.count) { targets[r] = 0u; }
  workgroupBarrier();
  if (r == 0u) {
    if (fits) {
      batch[B_NODES] = first_new + new_count;
      batch[B_EDGES] = edge_count + total_edges;
      targets[params.count] = evaluations;
    } else {
      batch[B_ERRORS] |= 4u;
      targets[params.count] = 0u;
    }
  }
}

// A deterministic stand-in for the network, read from the encoded planes so the CPU can compute the same outputs:
// logits in [−2, 2) and win, draw and loss probabilities, all exact in float32
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn fake_network(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.count) { return; }
  var h = 0x811c9dc5u;
  for (var i = 0u; i < INPUT_SIZE; i++) {
    let bits = bitcast<u32>(planes[b * INPUT_SIZE + i]);
    if (bits != 0u) { h = hash32(h ^ hash32(i ^ bits)); }
  }
  for (var j = 0u; j < POLICY_SIZE; j++) {
    fake_logits[b * POLICY_SIZE + j] = f32(hash32(h ^ (j * 0x9e3779b9u)) >> 8u) * 0.0000002384185791015625 - 2.0;
  }
  let w = f32((h >> 16u) & 255u) / 512.0;
  let l = f32(h >> 24u) / 512.0;
  fake_wdl[b * 3u] = w;
  fake_wdl[b * 3u + 1u] = 1.0 - w - l;
  fake_wdl[b * 3u + 2u] = l;
}

// One invocation per evaluation: priors as Lc0Evaluator's softmax over the legal moves, and v_φ = w − l (#append)
// params.pad holds the policy temperature as float32 bits
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn apply_evaluations(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= targets[params.count]) { return; }
  let node = targets[b];
  load_position(node * RECORD);
  let start = tree_nodes[node * NODE_WORDS];
  let count = tree_nodes[node * NODE_WORDS + 1u];
  let temperature = bitcast<f32>(params.pad);
  var top = -3.4e38;
  for (var a = 0u; a < count; a++) {
    let index = u32(policy_index(edge_data[(start + a) * EDGE_WORDS]));
    top = max(top, logits[b * POLICY_SIZE + index] / temperature);
  }
  var sum = 0.0;
  for (var a = 0u; a < count; a++) {
    let index = u32(policy_index(edge_data[(start + a) * EDGE_WORDS]));
    let weight = exp(logits[b * POLICY_SIZE + index] / temperature - top);
    edge_data[(start + a) * EDGE_WORDS + 1u] = bitcast<u32>(weight);
    sum += weight;
  }
  for (var a = 0u; a < count; a++) {
    let slot = (start + a) * EDGE_WORDS + 1u;
    edge_data[slot] = bitcast<u32>(bitcast<f32>(edge_data[slot]) / sum);
  }
  let value = wdl[b * 3u] - wdl[b * 3u + 2u];
  stats[node * STAT_WORDS + ${STAT.rawValue}u] = value;
  stats[node * STAT_WORDS + ${STAT.v}u] = value;
  stats[node * STAT_WORDS + ${STAT.M}u] = 1.0;
}

// Steps 9–11: retrospective reweighting of particles that ended at a new leaf, with the parent's policy after expansion and
// before backup, then one survivor per final slot (the smallest particle) carrying log Σ w of its group, in particle order
@compute @workgroup_size(${PMCTS_PARTICLE_LIMIT})
fn reweight_dedup(@builtin(local_invocation_id) lid: vec3<u32>) {
  let n = lid.x;
  let live = n < params.count;
  let eta = bitcast<f32>(params.pad);
  var final_slot = NO_CHILD;
  var log_weight = 0.0;
  if (live) {
    let base = particle_base(n);
    final_slot = batch[base];
    log_weight = bitcast<f32>(batch[base + 3u]);
    if (batch[base + 2u] == 0u) {
      let parent = sel_ends[n * 4u + 3u];
      log_weight += log_target(node_policy(parent, eta), final_slot) - edge_log_target(final_slot);
    }
  }
  wg_slot[n] = final_slot;
  wg_value[n] = log_weight;
  workgroupBarrier();
  var survivor = live;
  var top = -3.0e38;
  for (var m = 0u; m < params.count; m++) {
    if (wg_slot[m] == final_slot) {
      if (m < n) { survivor = false; }
      top = max(top, wg_value[m]);
    }
  }
  var sum = 0.0;
  for (var m = 0u; m < params.count; m++) {
    if (wg_slot[m] == final_slot) { sum += exp(wg_value[m] - top); }
  }
  if (live) {
    let base = particle_base(n);
    batch[base + 2u] = batch[base + 2u] | select(0u, 2u, survivor);
    batch[base + 3u] = bitcast<u32>(select(log_weight, top + log(sum), survivor));
  }
}

struct Through {
  found: bool,
  ret: f32,
}

// Whether node lies on survivor s's trajectory s_1 … s_T (plus the terminal node it ended at), and its return ν(s_t)
fn through(node: u32, s: u32, depth: u32) -> Through {
  var result = Through(false, 0.0);
  let base = particle_base(s);
  let length = sel_ends[s * 4u];
  let leaf = batch[base + 1u];
  let raw = node_raw(leaf);
  var at = 0u;
  for (var t = 0u; t < length; t++) {
    if (t > 0u) { at = tree_child[sel_paths[s * depth + t - 1u]]; }
    if (at == node) {
      result.found = true;
      result.ret = select(-raw, raw, ((length - t) & 1u) == 0u);
    }
  }
  if ((batch[base + 2u] & 1u) != 0u && leaf == node) {
    result.found = true;
    result.ret = raw;
  }
  return result;
}

// Steps 12–14: one invocation per node, summing the survivors through it in particle order (nodeBackups, updatedStatistics);
// every node it changes, and every new expanded node, is flagged for refresh_flagged
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn backup(@builtin(global_invocation_id) gid: vec3<u32>) {
  let node = gid.x;
  if (node >= batch[B_NODES]) { return; }
  let depth = batch[B_DEPTH];
  var count = 0u;
  var top = -3.0e38;
  for (var s = 0u; s < params.count; s++) {
    if ((batch[particle_base(s) + 2u] & 2u) != 0u && through(node, s, depth).found) {
      count++;
      top = max(top, bitcast<f32>(batch[particle_base(s) + 3u]));
    }
  }
  if (count > 0u) {
    var sum = 0.0;
    for (var s = 0u; s < params.count; s++) {
      if ((batch[particle_base(s) + 2u] & 2u) != 0u && through(node, s, depth).found) {
        sum += exp(bitcast<f32>(batch[particle_base(s) + 3u]) - top);
      }
    }
    let z = top + log(sum);
    var nu = 0.0;
    var squares = 0.0;
    for (var s = 0u; s < params.count; s++) {
      if ((batch[particle_base(s) + 2u] & 2u) != 0u) {
        let hit = through(node, s, depth);
        if (hit.found) {
          let w = exp(bitcast<f32>(batch[particle_base(s) + 3u]) - z);
          nu += w * hit.ret;
          squares += w * w;
        }
      }
    }
    let ess = 1.0 / squares;
    let m = node_m(node);
    let total = m + ess;
    stats[node * STAT_WORDS + ${STAT.M}u] = total;
    if (tree_nodes[node * NODE_WORDS + 2u] == KIND_EXPANDED) {
      let v = node_v(node);
      stats[node * STAT_WORDS + ${STAT.v}u] = v + ((nu - v) * ess) / total;
      tree_nodes[node * NODE_WORDS + 3u] = 1u;
    }
  }
}
`;
