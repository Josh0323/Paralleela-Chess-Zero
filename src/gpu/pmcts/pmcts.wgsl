// PMCTS v4 Algorithm 2 on the GPU, mirroring src/pmcts/particle.ts in float32 where the CPU uses float64
// An iteration is select_paths, expand, encode_planes (lc0.wgsl), the network, evaluate and backup; the counts stay on the GPU
// Appended to LC0_WGSL (chess/lc0.ts), whose bindings 0–11 and functions it uses, after the host's MAX_DEPTH constant;
// expand writes positions, which rules.wgsl binds read_write for it. Same single-exit style as chess/rules.wgsl

// Set by the host (search.ts) from src/pmcts/config.ts
override PARTICLE_LIMIT: u32;
override R: u32;
override LOG_ZERO: f32;
override ETA: f32;
override C_VISIT: f32;
override C_SCALE: f32;
override RESCALE_EPSILON: f32;

const ERROR_SELECTION: u32 = 1u;
const ERROR_NODE_CAPACITY: u32 = 2u;

// Node i's edges are the slots [i · MAX_MOVES, i · MAX_MOVES + edge_count), in legalMoveIds() order, so new leaves sorted by
// slot come out in ParticleMcts's node order. Values are for the side to move
struct Node {
  edge_count: u32,
  terminal: u32,
  // v_φ(s), or a terminal node's exact value
  raw: f32,
  // Eq. 9's running mean and its weight
  v: f32,
  m: f32,
}

struct Edge {
  key: u32,
  child: u32,
  // The quantized proposal's cumulative threshold (quantizeProposal), π_θ and log π_i
  threshold: u32,
  prior: f32,
  log_target: f32,
}

struct Particle {
  // path[0 … length) are the nodes the walk passed through, root first; final_slot is its last edge, NONE if the walk failed
  length: u32,
  final_slot: u32,
  // Where the last edge leads: a new leaf, or a terminal node that was already there, which is then also path[length]
  leaf: u32,
  ended_at_terminal: u32,
  // Eq. 7: Σ log π_i − log q̂ along the path
  log_weight: f32,
  path: array<u32, MAX_DEPTH + 1u>,
}

// Counts that pass between the kernels; any error bit stops the search
struct Search {
  node_count: u32,
  first_new: u32,
  new_count: u32,
  eval_count: u32,
  error: u32,
}

struct PmctsParams {
  particles: u32,
  iteration: u32,
  // hash32(seed)
  key: u32,
  node_capacity: u32,
  // The evaluator's policy temperature
  temperature: f32,
}

// For rootOutput(): M and −v of each root edge's child, or 0 and 0 when it has none
struct RootChild {
  visits: f32,
  q: f32,
}

@group(0) @binding(12) var<uniform> pmcts: PmctsParams;
@group(0) @binding(13) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(14) var<storage, read_write> edges: array<Edge>;
@group(0) @binding(15) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(16) var<storage, read_write> search: Search;
@group(0) @binding(17) var<storage, read> wdl: array<f32>;
@group(0) @binding(18) var<storage, read_write> root_children: array<RootChild>;

// q(s, a) = −v(child): a child is one ply on, so the other side is to move there (B1); v_mix stands in for a missing child
fn completed_q(slot: u32, v_mix: f32) -> f32 {
  let child = edges[slot].child;
  var q = v_mix;
  if (child != NONE) { q = -nodes[child].v; }
  return q;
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
  return log(edges[slot].prior) + p.beta * ((completed_q(slot, p.v_mix) - p.low) / p.range);
}

// nodePolicy() with the softmax normalizers, for the node's current children (src/pmcts/policy.ts)
fn node_policy(node: u32) -> Policy {
  var p: Policy;
  p.start = node * MAX_MOVES;
  p.count = nodes[node].edge_count;
  let raw = nodes[node].raw;

  // Eq. 46 rearranged so that equal values stay exactly equal in float32: the rescale below divides differences by
  // RESCALE_EPSILON = 1e-8, so a rounding error in v_mix on a tie would otherwise become a full β-sized policy change
  var visits = 0.0;
  var prior_sum = 0.0;
  var prior_dq = 0.0;
  var max_visits = 0.0;
  var reference_q = 0.0;
  var have_reference = false;
  for (var a = 0u; a < p.count; a++) {
    let child = edges[p.start + a].child;
    if (child != NONE) {
      let prior = edges[p.start + a].prior;
      let q = -nodes[child].v;
      if (!have_reference) {
        reference_q = q;
        have_reference = true;
      }
      visits += nodes[child].m;
      prior_sum += prior;
      prior_dq += prior * (q - reference_q);
      max_visits = max(max_visits, nodes[child].m);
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
    if (edges[p.start + a].prior > 0.0) {
      let l = policy_logit(p, p.start + a);
      top = max(top, l);
      top_proposal = max(top_proposal, l / ETA);
      p.positives++;
      p.last_positive = a;
    }
  }
  var sum = 0.0;
  var sum_proposal = 0.0;
  for (var a = 0u; a < p.count; a++) {
    if (edges[p.start + a].prior > 0.0) {
      let l = policy_logit(p, p.start + a);
      sum += exp(l - top);
      sum_proposal += exp(l / ETA - top_proposal);
    }
  }
  p.z = top + log(sum);
  p.z_proposal = top_proposal + log(sum_proposal);
  return p;
}

// log π_i(a|s) for one edge, LOG_ZERO when π_θ(a|s) = 0
fn log_target(p: Policy, slot: u32) -> f32 {
  return select(LOG_ZERO, policy_logit(p, slot) - p.z, edges[slot].prior > 0.0);
}

// The node's next snapshot (#refresh): log π_i and the integer thresholds of every edge (quantizeProposal)
fn refresh_node(node: u32) {
  let p = node_policy(node);
  var cumulative = 0.0;
  var previous = 0u;
  var seen = 0u;
  for (var a = 0u; a < p.count; a++) {
    let slot = p.start + a;
    var t = previous;
    var log_t = LOG_ZERO;
    if (edges[slot].prior > 0.0) {
      seen++;
      let l = policy_logit(p, slot);
      log_t = l - p.z;
      cumulative += exp(l / ETA - p.z_proposal);
      if (a == p.last_positive) {
        t = R;
      } else {
        t = min(max(round_half_up(cumulative * f32(R)), previous + 1u), R - (p.positives - seen));
      }
    }
    edges[slot].threshold = t;
    edges[slot].log_target = log_t;
    previous = t;
  }
}

// log q̂ of edge a from its integer mass, with quantizeProposal's expression
fn log_quantized(slot: u32, a: u32) -> f32 {
  var previous = 0u;
  if (a > 0u) { previous = edges[slot - 1u].threshold; }
  let mass = edges[slot].threshold - previous;
  return select(LOG_ZERO, log(f32(mass) / f32(R)), mass != 0u);
}

// Steps 4–6, one invocation per particle: a walk from the root that draws each edge by integer comparison (sampleEdge), so
// it takes ParticleMcts's path, until an edge without a child (a new leaf) or with a terminal child
@compute @workgroup_size(WORKGROUP_SIZE)
fn select_paths(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= pmcts.particles) { return; }
  var node = 0u;
  var t = 0u;
  var log_weight = 0.0;
  var final_slot = NONE;
  var leaf = NONE;
  var ended_at_terminal = 0u;
  var walking = true;
  while (walking) {
    if (t >= MAX_DEPTH || node >= search.node_count || nodes[node].terminal != 0u || nodes[node].edge_count == 0u) {
      walking = false;
    } else {
      // Draw t of particle n uses counter (i·N + n)·MAX_DEPTH + t; the host keeps it below 2^32
      let u = hash32(pmcts.key ^ ((pmcts.iteration * pmcts.particles + n) * MAX_DEPTH + t)) >> 8u;
      let base = node * MAX_MOVES;
      let count = nodes[node].edge_count;
      var a = 0u;
      while (a + 1u < count && u >= edges[base + a].threshold) { a++; }
      let slot = base + a;
      log_weight += edges[slot].log_target - log_quantized(slot, a);
      particles[n].path[t] = node;
      t++;
      let child = edges[slot].child;
      if (child == NONE) {
        final_slot = slot;
        walking = false;
      } else if (child >= search.node_count) {
        walking = false;
      } else if (nodes[child].terminal != 0u) {
        final_slot = slot;
        leaf = child;
        ended_at_terminal = 1u;
        particles[n].path[t] = child;
        walking = false;
      } else {
        node = child;
      }
    }
  }
  particles[n].length = t;
  particles[n].final_slot = final_slot;
  particles[n].leaf = leaf;
  particles[n].ended_at_terminal = ended_at_terminal;
  particles[n].log_weight = log_weight;
}

var<workgroup> wg_slot: array<u32, PARTICLE_LIMIT>;
var<workgroup> wg_first: array<u32, PARTICLE_LIMIT>;
var<workgroup> wg_new_slot: array<u32, PARTICLE_LIMIT>;
var<workgroup> wg_evaluate: array<u32, PARTICLE_LIMIT>;
var<workgroup> wg_failed: atomic<u32>;

// #append for one new node: the position after the move (made in the children scratch, then copied into the tree), its legal
// moves in key order as its edges, its status and its parent's link; returns whether it is terminal
fn create_node(node: u32, slot: u32, r: u32) -> bool {
  let parent = slot / MAX_MOVES;
  load_position(parent * RECORD);
  make_child(r * RECORD, parent, edges[slot].key);
  for (var w = 0u; w < RECORD; w++) {
    positions[node * RECORD + w] = children[r * RECORD + w];
  }

  // Checkmate, stalemate and the draw rules end the game
  load_position(node * RECORD);
  let list = r * MOVE_LIST;
  let legal = min(generate(list).count, MAX_MOVES);
  sort_move_keys(list, legal);
  let mated = legal == 0u && is_attacked(find_king(turn), turn ^ BLACK, NO_TRIAL);
  let terminal = legal == 0u || insufficient_material() || threefold(node) || halfmoves >= 100u;
  let value = select(0.0, -1.0, mated);
  let edge_count = select(legal, 0u, terminal);
  nodes[node] = Node(edge_count, select(0u, 1u, terminal), value, value, 1.0);
  for (var a = 0u; a < edge_count; a++) {
    edges[node * MAX_MOVES + a] = Edge(moves[list + 2u + a], NONE, 0u, 0.0, 0.0);
  }
  edges[slot].child = node;
  return terminal;
}

// Step 7, one workgroup: the distinct leaf slots, in ascending order, become nodes first_new, first_new + 1, …;
// thread r creates node first_new + r, and the non-terminal new nodes become the evaluation targets in that order
@compute @workgroup_size(PARTICLE_LIMIT)
fn expand(@builtin(local_invocation_id) lid: vec3<u32>) {
  let n = lid.x;
  let first_new = search.node_count;
  var slot = NONE;
  if (n < pmcts.particles) {
    if (particles[n].final_slot == NONE) { atomicOr(&wg_failed, ERROR_SELECTION); }
    if (particles[n].ended_at_terminal == 0u) { slot = particles[n].final_slot; }
  }
  wg_slot[n] = slot;
  workgroupBarrier();

  var first = slot != NONE;
  for (var m = 0u; m < n; m++) {
    if (wg_slot[m] == slot) { first = false; }
  }
  wg_first[n] = select(0u, 1u, first);
  workgroupBarrier();

  // A leaf's node is first_new plus the number of distinct leaf slots below its own
  var rank = 0u;
  var distinct = 0u;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (wg_first[m] == 1u) {
      distinct++;
      if (wg_slot[m] < slot) { rank++; }
    }
  }
  if (slot != NONE) { particles[n].leaf = first_new + rank; }
  if (first) { wg_new_slot[rank] = slot; }
  workgroupBarrier();

  var errors = search.error | atomicLoad(&wg_failed);
  if (first_new + distinct > pmcts.node_capacity) { errors |= ERROR_NODE_CAPACITY; }
  let new_count = select(distinct, 0u, errors != 0u);
  var terminal = true;
  if (n < new_count) { terminal = create_node(first_new + n, wg_new_slot[n], n); }
  wg_evaluate[n] = select(1u, 0u, terminal);
  workgroupBarrier();

  // The root pads the targets up to N, so the network always sees a full batch
  var index = 0u;
  var evaluations = 0u;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (m < n) { index += wg_evaluate[m]; }
    evaluations += wg_evaluate[m];
  }
  if (!terminal) { targets[index] = first_new + n; }
  if (n >= evaluations && n < pmcts.particles) { targets[n] = 0u; }
  storageBarrier();
  if (n == 0u) {
    search.node_count = first_new + new_count;
    search.first_new = first_new;
    search.new_count = new_count;
    search.eval_count = evaluations;
    search.error = errors;
  }
}

// Step 8, one invocation per target: priors as the evaluator's softmax over the legal moves, and v_φ = w − l (#append)
@compute @workgroup_size(WORKGROUP_SIZE)
fn evaluate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= search.eval_count) { return; }
  let node = targets[b];
  load_position(node * RECORD);
  let base = node * MAX_MOVES;
  let count = nodes[node].edge_count;
  var top = -3.4e38;
  for (var a = 0u; a < count; a++) {
    top = max(top, logits[b * POLICY + u32(policy_index(edges[base + a].key))] / pmcts.temperature);
  }
  var sum = 0.0;
  for (var a = 0u; a < count; a++) {
    let weight = exp(logits[b * POLICY + u32(policy_index(edges[base + a].key))] / pmcts.temperature - top);
    edges[base + a].prior = weight;
    sum += weight;
  }
  for (var a = 0u; a < count; a++) {
    edges[base + a].prior = edges[base + a].prior / sum;
  }
  let value = wdl[b * 3u] - wdl[b * 3u + 2u];
  nodes[node].raw = value;
  nodes[node].v = value;
  nodes[node].m = 1.0;
}

var<workgroup> wg_weight: array<f32, PARTICLE_LIMIT>;
var<workgroup> wg_survivor: array<u32, PARTICLE_LIMIT>;
var<workgroup> wg_group: array<f32, PARTICLE_LIMIT>;

// Nodes on survivor m's backup path: the walk, and the terminal node it ended at
fn path_length(m: u32) -> u32 {
  return particles[m].length + particles[m].ended_at_terminal;
}

// A node has one depth, so depth t is the only place on a path where it can be
fn through(m: u32, t: u32, node: u32) -> bool {
  return wg_survivor[m] == 1u && t < path_length(m) && particles[m].path[t] == node;
}

// Survivor m's return at depth t: its leaf's value from the side to move there, as the sides alternate each ply
fn path_return(m: u32, t: u32) -> f32 {
  let raw = nodes[particles[m].leaf].raw;
  return select(-raw, raw, ((particles[m].length - t) & 1u) == 0u);
}

// Work item s · (MAX_DEPTH + 1) + t is depth t of survivor s's path; it owns the node there when no smaller survivor passes it
fn owned_node(item: u32) -> u32 {
  let s = item / (MAX_DEPTH + 1u);
  let t = item % (MAX_DEPTH + 1u);
  var owned = wg_survivor[s] == 1u && t < path_length(s);
  var node = NONE;
  if (owned) {
    node = particles[s].path[t];
    for (var m = 0u; m < s && owned; m++) {
      if (through(m, t, node)) { owned = false; }
    }
  }
  return select(NONE, node, owned);
}

// Eqs. 8–9 at one node, over the survivors through it in particle order (nodeBackups, updatedStatistics)
fn update_node(node: u32, t: u32) {
  var top = -3.0e38;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (through(m, t, node)) { top = max(top, wg_group[m]); }
  }
  var sum = 0.0;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (through(m, t, node)) { sum += exp(wg_group[m] - top); }
  }
  let z = top + log(sum);
  var nu = 0.0;
  var squares = 0.0;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (through(m, t, node)) {
      let w = exp(wg_group[m] - z);
      nu += w * path_return(m, t);
      squares += w * w;
    }
  }
  let ess = 1.0 / squares;
  let total = nodes[node].m + ess;
  if (nodes[node].terminal == 0u) {
    let v = nodes[node].v;
    nodes[node].v = v + ((nu - v) * ess) / total;
  }
  nodes[node].m = total;
}

// Steps 9–14 and the next snapshots, one workgroup:
//   A. a particle that ended at a new leaf is reweighted with its parent's policy after expansion and before any update
//   B. the smallest particle per final slot survives, carrying log Σ w of its group in particle order (deduplicate)
//   C. the owner of each node on a surviving path applies Eq. 9 to it
//   D. those nodes, when expanded, and the new expanded nodes get their next thresholds; the root summary is rewritten
@compute @workgroup_size(PARTICLE_LIMIT)
fn backup(@builtin(local_invocation_id) lid: vec3<u32>) {
  let n = lid.x;
  // A particle that never walked, as when the root is first evaluated, takes no part; nor does any after an error
  let walked = search.error == 0u && n < pmcts.particles && particles[n].length > 0u;
  var final_slot = NONE;
  var log_weight = 0.0;
  if (walked) {
    final_slot = particles[n].final_slot;
    log_weight = particles[n].log_weight;
    if (particles[n].ended_at_terminal == 0u) {
      log_weight += log_target(node_policy(final_slot / MAX_MOVES), final_slot) - edges[final_slot].log_target;
    }
  }
  wg_slot[n] = final_slot;
  wg_weight[n] = log_weight;
  workgroupBarrier();

  var survivor = walked;
  var top = -3.0e38;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (wg_slot[m] == final_slot) {
      if (m < n) { survivor = false; }
      top = max(top, wg_weight[m]);
    }
  }
  var sum = 0.0;
  for (var m = 0u; m < pmcts.particles; m++) {
    if (wg_slot[m] == final_slot) { sum += exp(wg_weight[m] - top); }
  }
  wg_survivor[n] = select(0u, 1u, survivor);
  wg_group[n] = top + log(sum);
  // A's policies read the v and M that C changes
  storageBarrier();
  workgroupBarrier();

  let items = pmcts.particles * (MAX_DEPTH + 1u);
  for (var item = n; item < items; item += PARTICLE_LIMIT) {
    let node = owned_node(item);
    if (node != NONE) { update_node(node, item % (MAX_DEPTH + 1u)); }
  }
  storageBarrier();

  for (var item = n; item < items; item += PARTICLE_LIMIT) {
    let node = owned_node(item);
    if (node != NONE && nodes[node].terminal == 0u) { refresh_node(node); }
  }
  for (var r = n; r < search.new_count; r += PARTICLE_LIMIT) {
    let node = search.first_new + r;
    if (nodes[node].terminal == 0u) { refresh_node(node); }
  }
  for (var a = n; a < nodes[0].edge_count; a += PARTICLE_LIMIT) {
    let child = edges[a].child;
    var summary = RootChild(0.0, 0.0);
    if (child != NONE) { summary = RootChild(nodes[child].m, -nodes[child].v); }
    root_children[a] = summary;
  }
}
