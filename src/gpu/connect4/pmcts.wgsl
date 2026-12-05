// Connect 4 for the PMCTS kernels, before pmcts.wgsl: src/connect4/state.ts's rules and encodeConnect4
// (src/connect4/evaluator.ts) on the position records of pmcts.ts, with the chess kernels' bindings and four-word params

// Set by the host (pmcts.ts)
override WORKGROUP_SIZE: u32;
override RECORD: u32;
override MOVE_LIST: u32;
override COLUMNS: u32;
override ROWS: u32;

struct Params {
  count: u32,
  write_keys: u32,
  stride: u32,
  pad: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<u32>;
@group(0) @binding(1) var<storage, read_write> moves: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> children: array<u32>;
@group(0) @binding(7) var<storage, read_write> planes: array<f32>;
@group(0) @binding(8) var<storage, read> logits: array<f32>;
@group(0) @binding(11) var<storage, read_write> targets: array<u32>;

var<private> pos_base: u32;
var<private> ply: u32;

fn load_position(base: u32) {
  pos_base = base;
  ply = positions[base + 7u];
}

fn height(column: u32) -> u32 {
  return positions[pos_base + column] >> 8u;
}

// In the loaded position: 1 for the first player's disc, 2 for the second's, 0 for an empty cell or one off the board
fn disc_at(column: i32, row: i32) -> u32 {
  var disc = 0u;
  if (column >= 0 && column < i32(COLUMNS) && row >= 0 && row < i32(height(u32(column)))) {
    disc = select(2u, 1u, ((positions[pos_base + u32(column)] >> u32(row)) & 1u) != 0u);
  }
  return disc;
}

// Only lines through the new disc can have become four in a row
fn connects_four(column: u32, row: u32, disc: u32) -> bool {
  var four = false;
  for (var d = 0; d < 4; d++) {
    let step = select(select(select(vec2<i32>(1, -1), vec2<i32>(1, 1), d == 2), vec2<i32>(0, 1), d == 1), vec2<i32>(1, 0), d == 0);
    var count = 1;
    for (var side = -1; side <= 1; side += 2) {
      var open = true;
      for (var k = 1; k < 4; k++) {
        let at = vec2<i32>(i32(column), i32(row)) + step * (k * side);
        open = open && disc_at(at.x, at.y) == disc;
        count += select(0, 1, open);
      }
    }
    four = four || count >= 4;
  }
  return four;
}

// The loaded position after a disc drops into column key
fn make_child(out: u32, parent: u32, key: u32) {
  let first = (ply & 1u) == 0u;
  let row = height(key);
  for (var column = 0u; column < COLUMNS; column++) {
    children[out + column] = positions[pos_base + column];
  }
  children[out + key] = ((row + 1u) << 8u) | (positions[pos_base + key] & 255u) | select(0u, 1u << row, first);
  children[out + 7u] = ply + 1u;
  children[out + 8u] = select(0u, 1u, connects_four(key, row, select(2u, 1u, first)));
  children[out + 9u] = parent;
  children[out + 10u] = key;
}

// The open columns from the left; four in a row loses for the side to move, and a full board draws
fn expand_node(node: u32, out_base: u32) -> Expansion {
  load_position(node * RECORD);
  let won = positions[pos_base + 8u] != 0u;
  var legal = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    if (!won && height(column) < ROWS) {
      moves[out_base + 2u + legal] = column;
      legal++;
    }
  }
  return Expansion(legal, won || legal == 0u, select(0.0, -1.0, won));
}

// A logit per column
fn policy_index(key: u32) -> i32 {
  return i32(key);
}

// rules.wgsl's hash32, for fake_network
fn hash32(v: u32) -> u32 {
  var x = v;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// One invocation per target: the side to move's discs, then the opponent's, at row · COLUMNS + column from the bottom
@compute @workgroup_size(WORKGROUP_SIZE)
fn encode_planes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.count) { return; }
  load_position(targets[b] * RECORD);
  let cells = ROWS * COLUMNS;
  let mover = (ply & 1u) + 1u;
  for (var row = 0u; row < ROWS; row++) {
    for (var column = 0u; column < COLUMNS; column++) {
      let disc = disc_at(i32(column), i32(row));
      let cell = b * 2u * cells + row * COLUMNS + column;
      planes[cell] = select(0.0, 1.0, disc == mover);
      planes[cell + cells] = select(0.0, 1.0, disc != 0u && disc != mover);
    }
  }
}
