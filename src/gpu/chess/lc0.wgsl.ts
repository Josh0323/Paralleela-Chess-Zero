// lc0's input encoder and policy decoder in WGSL, appended to the rules kernels whose functions they use
// encode_planes matches encodeClassical112(lc0HistoryFens(state)) bit for bit; policy_priors matches Lc0Evaluator's
// softmax over the legal moves, in float32 instead of float64
// History comes from parent links, so a position's ancestors must be in the same positions buffer

import { positionFromFen } from '../../chess/mailbox/position.js';
import { STANDARD_START_FEN } from '../../chess/state.js';
import { LC0_INPUT_PLANES } from '../../engine/lc0/encoding.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import { POSITION_WORDS, packPosition } from './layout.js';
import { RULES_WGSL, RULES_WORKGROUP_SIZE } from './rules.wgsl.js';

export const LC0_BINDINGS = Object.freeze({ planes: 7, logits: 8, policyTable: 9, priors: 10, targets: 11 });

function startBoardWords(): number[] {
  const words = new Uint32Array(POSITION_WORDS);
  packPosition(positionFromFen(STANDARD_START_FEN), words, 0);
  return Array.from(words.subarray(0, 8));
}

export const LC0_WGSL =
  RULES_WGSL +
  /* wgsl */ `
const PLANES: u32 = ${LC0_INPUT_PLANES}u;
const POLICY: u32 = ${LC0_POLICY_SIZE}u;

@group(0) @binding(7) var<storage, read_write> planes: array<f32>;
@group(0) @binding(8) var<storage, read> logits: array<f32>;
@group(0) @binding(9) var<storage, read> policy_table: array<i32>;
@group(0) @binding(10) var<storage, read_write> priors: array<f32>;
@group(0) @binding(11) var<storage, read_write> targets: array<u32>;

fn parent_of(p: u32) -> u32 {
  return positions[p * RECORD + 12u];
}

// For the loaded position: chess.js's FEN shows the en passant square only when a capture onto it is legal
fn ep_capture_legal() -> bool {
  var legal = false;
  if (ep != NO_SQUARE) {
    let pushed = ep + select(-8, 8, turn == BLACK);
    let king = find_king(turn);
    for (var df = -1; df <= 1; df += 2) {
      let file = (pushed & 7) + df;
      if (file >= 0 && file <= 7 && board_at(pushed + df) == (PAWN | turn)) {
        if (leaves_king_safe(pushed + df, ep, 0u, king)) { legal = true; }
      }
    }
  }
  return legal;
}

// lc0 compares positions by their FEN fields, so the hash drops an en passant square no capture can use
fn fen_hash(p: u32) -> vec2<u32> {
  load_position(p * RECORD);
  var h = vec2<u32>(positions[p * RECORD + 10u], positions[p * RECORD + 11u]);
  if (ep != NO_SQUARE && !ep_capture_legal()) {
    let file = u32(ep & 7);
    h ^= vec2<u32>(zobrist_key(EP_KEY_BASE + file, 0u), zobrist_key(EP_KEY_BASE + file, 1u));
  }
  return h;
}

// lc0RepetitionCounts() >= 1: an equal position 2, 4, … plies back, up to and including the first with a zero halfmove clock
fn repeated(p: u32) -> bool {
  let key = fen_hash(p);
  var found = false;
  var done = false;
  var j = parent_of(p);
  if (j != NONE) { j = parent_of(j); }
  for (var guard = 0u; guard < 100000u && !done; guard++) {
    if (j == NONE) {
      done = true;
    } else {
      let candidate = fen_hash(j);
      if (all(candidate == key)) {
        found = true;
        done = true;
      } else if (halfmoves == 0u) {
        done = true;
      } else {
        j = parent_of(j);
        if (j != NONE) { j = parent_of(j); }
      }
    }
  }
  return found;
}

// White to move with all four castling rights; the start board can have no en passant square
fn is_start_position(p: u32) -> bool {
  let r = p * RECORD;
  return (positions[r + 8u] & 31u) == 30u && ${startBoardWords().map((w, i) => `positions[r + ${i}u] == ${w}u`).join(' && ')};
}

fn write_plane(out: u32, plane: u32, value: f32) {
  for (var sq = 0u; sq < 64u; sq++) {
    planes[out + plane * 64u + sq] = value;
  }
}

// One invocation per (target, history step); step 0 also writes the eight auxiliary planes
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn encode_planes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x / 8u;
  let step = gid.x % 8u;
  if (b >= params.count) { return; }
  let p = targets[b];
  let out = b * PLANES * 64u;
  let black = (positions[p * RECORD + 8u] & 1u) != 0u;

  var at = p;
  var exists = true;
  for (var i = 0u; i < step; i++) {
    if (exists) {
      let parent = parent_of(at);
      if (parent == NONE) { exists = false; } else { at = parent; }
    }
  }
  // When the history is shorter than step, at is now its oldest position, which pads the missing steps
  let base_plane = step * 13u;
  for (var plane = 0u; plane < 13u; plane++) {
    write_plane(out, base_plane + plane, 0.0);
  }
  let pad = !exists;
  if (!pad || !is_start_position(at)) {
    load_position(at * RECORD);
    var undo_from = NO_SQUARE;
    var undo_to = NO_SQUARE;
    if (pad && ep_capture_legal()) {
      let file = ep & 7;
      let white_push = (ep >> 3u) == 2;
      undo_from = select(6, 1, white_push) * 8 + file;
      undo_to = select(4, 3, white_push) * 8 + file;
    }
    for (var sq = 0; sq < 64; sq++) {
      var piece = board_at(sq);
      if (sq == undo_from) { piece = board_at(undo_to); }
      if (sq == undo_to) { piece = 0u; }
      if (piece != 0u) {
        let ours = ((piece & BLACK) == 0u) != black;
        let kind = (piece & 7u) - 1u;
        let rank = sq >> 3u;
        let cell = u32(select(rank, 7 - rank, black) * 8 + (sq & 7));
        planes[out + (base_plane + kind + select(6u, 0u, ours)) * 64u + cell] = 1.0;
      }
    }
    if (!pad && repeated(at)) { write_plane(out, base_plane + 12u, 1.0); }
  }

  if (step == 0u) {
    load_position(p * RECORD);
    let ours = select(castling & 3u, (castling >> 2u) & 3u, black);
    let theirs = select((castling >> 2u) & 3u, castling & 3u, black);
    write_plane(out, 104u, select(0.0, 1.0, (ours & 2u) != 0u));
    write_plane(out, 105u, select(0.0, 1.0, (ours & 1u) != 0u));
    write_plane(out, 106u, select(0.0, 1.0, (theirs & 2u) != 0u));
    write_plane(out, 107u, select(0.0, 1.0, (theirs & 1u) != 0u));
    write_plane(out, 108u, select(0.0, 1.0, black));
    write_plane(out, 109u, f32(halfmoves));
    write_plane(out, 110u, 0.0);
    write_plane(out, 111u, 1.0);
  }
}

// lc0PolicyIndex(): castling as king takes rook, black mirrored, and a knight promotion shares the plain move's entry
fn policy_index(key: u32) -> i32 {
  let src = key_from(key);
  var to = key_to(key);
  if ((board_at(src) & 7u) == KING && abs(to - src) == 2) {
    to = (src & 56) + select(0, 7, to > src);
  }
  let flip = select(0, 56, turn == BLACK);
  let digit = key % 5u;
  // Table promotion codes: none 0, q 1, r 2, b 3; key digits: none 0, b 1, n 2, q 3, r 4
  let code = unpack(${[0, 3, 0, 1, 2].reduce((packed, value, i) => packed + value * 4 ** i, 0)}u, 2u, digit);
  return policy_table[(u32(src ^ flip) * 64u + u32(to ^ flip)) * 4u + code];
}

// One invocation per target: priors[b · MAX_MOVES + i] for the i-th legal move in key order
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn policy_priors(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= params.count) { return; }
  let p = targets[b];
  load_position(p * RECORD);
  let list = p * params.stride;
  let n = min(moves[list], MAX_MOVES);
  let temperature = bitcast<f32>(params.pad);
  var top = -3.4e38;
  for (var i = 0u; i < n; i++) {
    top = max(top, logits[b * POLICY + u32(policy_index(moves[list + 2u + i]))] / temperature);
  }
  var sum = 0.0;
  for (var i = 0u; i < n; i++) {
    let weight = exp(logits[b * POLICY + u32(policy_index(moves[list + 2u + i]))] / temperature - top);
    priors[b * MAX_MOVES + i] = weight;
    sum += weight;
  }
  for (var i = 0u; i < n; i++) {
    priors[b * MAX_MOVES + i] = priors[b * MAX_MOVES + i] / sum;
  }
}
`;
