// Chess rules in WGSL, one invocation per position, mirroring src/chess/mailbox function by function
// legal_moves writes sorted legal move keys; expand_all and make_moves write child positions
// Functions have a single exit, with no break, continue or per-case return: on macOS 26.5 Apple's Metal compiler
// (under Chrome 158 and dawn.node alike) miscompiled such early exits here and returned wrong moves

import { CASTLING_KEY_BASE, EP_KEY_BASE, KEY_SALT, SIDE_KEY } from '../../chess/mailbox/position.js';
import { MAX_MOVES, MOVE_LIST_WORDS, NONE, POSITION_WORDS } from './layout.js';

export const RULES_WORKGROUP_SIZE = 64;

const KNIGHT_STEPS = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]] as const;
const KING_STEPS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]] as const;

const pack = (values: readonly number[], bits: number): number => values.reduce((packed, value, i) => packed + value * 2 ** (bits * i), 0);
export const RULES_BINDINGS = Object.freeze({ positions: 0, moves: 1, params: 2, offsets: 3, children: 4, requests: 5, statuses: 6 });

// Status word: bits 0–1 kind; for a draw, the reasons in the bits above
export const STATUS = Object.freeze({ ongoing: 0, checkmate: 1, draw: 2, stalemate: 4, insufficientMaterial: 8, threefold: 16, fiftyMove: 32 });

export const RULES_WGSL = /* wgsl */ `
const PAWN: u32 = 1u;
const KNIGHT: u32 = 2u;
const BISHOP: u32 = 3u;
const ROOK: u32 = 4u;
const QUEEN: u32 = 5u;
const KING: u32 = 6u;
const BLACK: u32 = 8u;
const WHITE_KINGSIDE: u32 = 1u;
const WHITE_QUEENSIDE: u32 = 2u;
const BLACK_KINGSIDE: u32 = 4u;
const BLACK_QUEENSIDE: u32 = 8u;
const NO_SQUARE: i32 = -1;
const RECORD: u32 = ${POSITION_WORDS}u;
const MAX_MOVES: u32 = ${MAX_MOVES}u;
const MOVE_LIST: u32 = ${MOVE_LIST_WORDS}u;
const NONE: u32 = ${NONE}u;
const KEY_SALT: u32 = ${KEY_SALT}u;
const CASTLING_KEY_BASE: u32 = ${CASTLING_KEY_BASE}u;
const EP_KEY_BASE: u32 = ${EP_KEY_BASE}u;
const SIDE_KEY: u32 = ${SIDE_KEY}u;

// stride is the move-list words per position: MOVE_LIST with keys, 2 for count and flags only
struct Params {
  count: u32,
  write_keys: u32,
  stride: u32,
  pad: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<u32>;
@group(0) @binding(1) var<storage, read_write> moves: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> children: array<u32>;
@group(0) @binding(5) var<storage, read> requests: array<u32>;
@group(0) @binding(6) var<storage, read_write> statuses: array<u32>;

// The loaded position: its board stays in positions[], the rest is unpacked here
var<private> pos_base: u32;
var<private> turn: u32;
var<private> castling: u32;
var<private> ep: i32;
var<private> halfmoves: u32;
var<private> fullmoves: u32;

fn load_position(base: u32) {
  pos_base = base;
  let flags = positions[base + 8u];
  turn = select(0u, BLACK, (flags & 1u) != 0u);
  castling = (flags >> 1u) & 15u;
  let e = (flags >> 8u) & 127u;
  ep = select(i32(e), NO_SQUARE, e == 64u);
  halfmoves = flags >> 16u;
  fullmoves = positions[base + 9u];
}

fn board_at(sq: i32) -> u32 {
  return (positions[pos_base + u32(sq >> 3u)] >> (4u * u32(sq & 7))) & 15u;
}

// Small tables are packed into u32 constants, which avoids a switch with a return per case
fn unpack(table: u32, bits: u32, index: u32) -> u32 {
  return (table >> (bits * index)) & ((1u << bits) - 1u);
}

fn knight_step(i: i32) -> vec2<i32> {
  return vec2<i32>(i32(unpack(${pack(KNIGHT_STEPS.map(([x]) => x + 2), 3)}u, 3u, u32(i))) - 2, i32(unpack(${pack(KNIGHT_STEPS.map(([, y]) => y + 2), 3)}u, 3u, u32(i))) - 2);
}

// Even directions are orthogonal, odd ones diagonal
fn king_step(i: i32) -> vec2<i32> {
  return vec2<i32>(i32(unpack(${pack(KING_STEPS.map(([x]) => x + 1), 2)}u, 2u, u32(i))) - 1, i32(unpack(${pack(KING_STEPS.map(([, y]) => y + 1), 2)}u, 2u, u32(i))) - 1);
}

// Key digits: none 0, b 1, n 2, q 3, r 4
fn promotion_digit(kind: u32) -> u32 {
  return unpack(${pack([0, 0, 2, 1, 4, 3, 0], 3)}u, 3u, kind);
}

fn promotion_kind(digit: u32) -> u32 {
  return unpack(${pack([0, 3, 2, 5, 4], 3)}u, 3u, digit);
}

fn on_board(file: i32, rank: i32) -> bool {
  return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

// A move under a legality test, applied virtually: piece_at() reads the board as if it had been played
struct Trial {
  src: i32,
  to: i32,
  piece: u32,
  ep_pawn: i32,
  rook_from: i32,
  rook_to: i32,
}

const NO_TRIAL = Trial(NO_SQUARE, NO_SQUARE, 0u, NO_SQUARE, NO_SQUARE, NO_SQUARE);

fn piece_at(sq: i32, t: Trial) -> u32 {
  var piece = board_at(sq);
  if (t.src != NO_SQUARE) {
    if (sq == t.src || sq == t.ep_pawn || sq == t.rook_from) { piece = 0u; }
    if (sq == t.rook_to) { piece = ROOK | turn; }
    if (sq == t.to) { piece = t.piece; }
  }
  return piece;
}

fn is_attacked(sq: i32, by: u32, t: Trial) -> bool {
  let file = sq & 7;
  let rank = sq >> 3u;
  var hit = false;
  let pawn_rank = select(rank - 1, rank + 1, by == BLACK);
  if (pawn_rank >= 0 && pawn_rank < 8) {
    if (file > 0 && piece_at(pawn_rank * 8 + file - 1, t) == (PAWN | by)) { hit = true; }
    if (file < 7 && piece_at(pawn_rank * 8 + file + 1, t) == (PAWN | by)) { hit = true; }
  }
  for (var i = 0; i < 8; i++) {
    let n = vec2<i32>(file, rank) + knight_step(i);
    if (on_board(n.x, n.y)) {
      if (piece_at(n.y * 8 + n.x, t) == (KNIGHT | by)) { hit = true; }
    }
    let k = vec2<i32>(file, rank) + king_step(i);
    if (on_board(k.x, k.y)) {
      if (piece_at(k.y * 8 + k.x, t) == (KING | by)) { hit = true; }
    }
  }
  for (var d = 0; d < 8; d++) {
    let dir = king_step(d);
    let slider = select(ROOK, BISHOP, (d & 1) == 1) | by;
    var at = vec2<i32>(file, rank) + dir;
    var open = true;
    for (var n = 0; n < 7; n++) {
      if (open && on_board(at.x, at.y)) {
        let piece = piece_at(at.y * 8 + at.x, t);
        if (piece != 0u) {
          if (piece == slider || piece == (QUEEN | by)) { hit = true; }
          open = false;
        }
      } else {
        open = false;
      }
      at += dir;
    }
  }
  return hit;
}

fn find_king(color: u32) -> i32 {
  var king = NO_SQUARE;
  for (var sq = 0; sq < 64; sq++) {
    if (board_at(sq) == (KING | color)) { king = sq; }
  }
  return king;
}

fn is_ep_capture(src: i32, to: i32) -> bool {
  return (board_at(src) & 7u) == PAWN && to == ep && board_at(to) == 0u && (src & 7) != (to & 7);
}

// leavesKingSafe() on the CPU plays the move on a scratch board; here the board is read through the trial instead
fn leaves_king_safe(src: i32, to: i32, promotion: u32, king: i32) -> bool {
  let moving = board_at(src);
  let kind = moving & 7u;
  var t = Trial(src, to, select(moving, promotion | turn, promotion != 0u), NO_SQUARE, NO_SQUARE, NO_SQUARE);
  if (is_ep_capture(src, to)) { t.ep_pawn = to + select(-8, 8, turn == BLACK); }
  if (kind == KING && abs(to - src) == 2) {
    t.rook_from = select(to - 2, to + 1, to > src);
    t.rook_to = select(to + 1, to - 1, to > src);
  }
  return !is_attacked(select(king, to, kind == KING), turn ^ BLACK, t);
}

fn move_key(src: i32, to: i32, promotion: u32) -> u32 {
  let ff = u32(src & 7);
  let fr = u32(src >> 3u);
  let tf = u32(to & 7);
  let tr = u32(to >> 3u);
  return (((ff * 8u + fr) * 8u + tf) * 8u + tr) * 5u + promotion_digit(promotion);
}

fn key_from(key: u32) -> i32 {
  let index = key / 320u;
  return i32((index & 7u) * 8u + (index >> 3u));
}

fn key_to(key: u32) -> i32 {
  let index = (key / 5u) % 64u;
  return i32((index & 7u) * 8u + (index >> 3u));
}

// 1 when the move is legal, after writing its key at slot
fn add_move(src: i32, to: i32, promotion: u32, king: i32, out_base: u32, slot: u32) -> u32 {
  var added = 0u;
  if (leaves_king_safe(src, to, promotion, king)) {
    if (params.write_keys != 0u && slot < MAX_MOVES) {
      moves[out_base + 2u + slot] = move_key(src, to, promotion);
    }
    added = 1u;
  }
  return added;
}

fn add_pawn_moves(src: i32, to: i32, last_rank: i32, king: i32, out_base: u32, slot: u32) -> u32 {
  var added = 0u;
  if ((to >> 3u) != last_rank) {
    added = add_move(src, to, 0u, king, out_base, slot);
  } else {
    added = add_move(src, to, KNIGHT, king, out_base, slot);
    added += add_move(src, to, BISHOP, king, out_base, slot + added);
    added += add_move(src, to, ROOK, king, out_base, slot + added);
    added += add_move(src, to, QUEEN, king, out_base, slot + added);
  }
  return added;
}

fn is_enemy(piece: u32) -> bool {
  return piece != 0u && (piece & BLACK) != turn;
}

struct Generated {
  count: u32,
  ep_legal: bool,
}

fn generate(out_base: u32) -> Generated {
  let king = find_king(turn);
  let them = turn ^ BLACK;
  let forward = select(8, -8, turn == BLACK);
  let start_rank = select(1, 6, turn == BLACK);
  let last_rank = select(7, 0, turn == BLACK);
  var count = 0u;
  var ep_legal = false;
  for (var src = 0; src < 64; src++) {
    let piece = board_at(src);
    let kind = select(0u, piece & 7u, piece != 0u && (piece & BLACK) == turn);
    let here = vec2<i32>(src & 7, src >> 3u);
    if (kind == PAWN) {
      let one = src + forward;
      if (board_at(one) == 0u) {
        count += add_pawn_moves(src, one, last_rank, king, out_base, count);
        if (here.y == start_rank && board_at(one + forward) == 0u) { count += add_move(src, one + forward, 0u, king, out_base, count); }
      }
      for (var df = -1; df <= 1; df += 2) {
        if (here.x + df >= 0 && here.x + df <= 7) {
          let to = one + df;
          if (is_enemy(board_at(to))) {
            count += add_pawn_moves(src, to, last_rank, king, out_base, count);
          } else if (to == ep) {
            let added = add_move(src, to, 0u, king, out_base, count);
            count += added;
            ep_legal = ep_legal || added == 1u;
          }
        }
      }
    } else if (kind == KNIGHT || kind == KING) {
      for (var i = 0; i < 8; i++) {
        let at = here + select(king_step(i), knight_step(i), kind == KNIGHT);
        if (on_board(at.x, at.y)) {
          let occupant = board_at(at.y * 8 + at.x);
          if (occupant == 0u || is_enemy(occupant)) { count += add_move(src, at.y * 8 + at.x, 0u, king, out_base, count); }
        }
      }
    } else if (kind == BISHOP || kind == ROOK || kind == QUEEN) {
      for (var d = 0; d < 8; d++) {
        let wanted = !((kind == ROOK && (d & 1) == 1) || (kind == BISHOP && (d & 1) == 0));
        let dir = king_step(d);
        var at = here + dir;
        var open = wanted;
        for (var n = 0; n < 7; n++) {
          if (open && on_board(at.x, at.y)) {
            let occupant = board_at(at.y * 8 + at.x);
            if (occupant == 0u || is_enemy(occupant)) { count += add_move(src, at.y * 8 + at.x, 0u, king, out_base, count); }
            if (occupant != 0u) { open = false; }
          } else {
            open = false;
          }
          at += dir;
        }
      }
    }
  }

  let home = select(4, 60, turn == BLACK);
  if (board_at(home) == (KING | turn)) {
    let kingside = select(WHITE_KINGSIDE, BLACK_KINGSIDE, turn == BLACK);
    let queenside = select(WHITE_QUEENSIDE, BLACK_QUEENSIDE, turn == BLACK);
    if ((castling & kingside) != 0u && board_at(home + 1) == 0u && board_at(home + 2) == 0u &&
        !is_attacked(home, them, NO_TRIAL) && !is_attacked(home + 1, them, NO_TRIAL) && !is_attacked(home + 2, them, NO_TRIAL)) {
      count += add_move(home, home + 2, 0u, king, out_base, count);
    }
    if ((castling & queenside) != 0u && board_at(home - 1) == 0u && board_at(home - 2) == 0u && board_at(home - 3) == 0u &&
        !is_attacked(home, them, NO_TRIAL) && !is_attacked(home - 1, them, NO_TRIAL) && !is_attacked(home - 2, them, NO_TRIAL)) {
      count += add_move(home, home - 2, 0u, king, out_base, count);
    }
  }
  return Generated(count, ep_legal);
}

fn hash32(v: u32) -> u32 {
  var x = v;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn zobrist_key(index: u32, half: u32) -> u32 {
  return hash32(((index << 1u) | half) + KEY_SALT);
}

fn child_at(base: u32, sq: i32) -> u32 {
  return (children[base + u32(sq >> 3u)] >> (4u * u32(sq & 7))) & 15u;
}

fn set_child(base: u32, sq: i32, piece: u32) {
  let w = base + u32(sq >> 3u);
  let shift = 4u * u32(sq & 7);
  children[w] = (children[w] & ~(15u << shift)) | (piece << shift);
}

fn rook_home_right(sq: i32) -> u32 {
  return select(0u, WHITE_QUEENSIDE, sq == 0) | select(0u, WHITE_KINGSIDE, sq == 7) |
    select(0u, BLACK_QUEENSIDE, sq == 56) | select(0u, BLACK_KINGSIDE, sq == 63);
}

// Writes the loaded position after key at children[out], as makeMove does; the loaded position is not changed
fn make_child(out: u32, parent: u32, key: u32) {
  for (var w = 0u; w < 8u; w++) {
    children[out + w] = positions[pos_base + w];
  }
  let src = key_from(key);
  let to = key_to(key);
  let promotion = promotion_kind(key % 5u);
  let them = turn ^ BLACK;
  let piece = board_at(src);
  let kind = piece & 7u;
  let captured = board_at(to);

  set_child(out, to, select(piece, promotion | turn, promotion != 0u));
  set_child(out, src, 0u);
  if (is_ep_capture(src, to)) { set_child(out, to + select(-8, 8, turn == BLACK), 0u); }

  var rights = castling;
  if (kind == KING) {
    rights &= select(~(WHITE_KINGSIDE | WHITE_QUEENSIDE), ~(BLACK_KINGSIDE | BLACK_QUEENSIDE), turn == BLACK);
    if (to - src == 2) {
      set_child(out, to - 1, board_at(to + 1));
      set_child(out, to + 1, 0u);
    } else if (src - to == 2) {
      set_child(out, to + 1, board_at(to - 2));
      set_child(out, to - 2, 0u);
    }
  }
  rights &= ~(rook_home_right(src) | rook_home_right(to)) & 15u;

  var next_ep = NO_SQUARE;
  if (kind == PAWN && abs(to - src) == 16) {
    let file = to & 7;
    if ((file > 0 && child_at(out, to - 1) == (PAWN | them)) || (file < 7 && child_at(out, to + 1) == (PAWN | them))) {
      next_ep = (src + to) / 2;
    }
  }
  let next_halfmoves = select(halfmoves + 1u, 0u, kind == PAWN || captured != 0u);
  let next_fullmoves = select(fullmoves, fullmoves + 1u, turn == BLACK);

  var h = vec2<u32>(zobrist_key(CASTLING_KEY_BASE + rights, 0u), zobrist_key(CASTLING_KEY_BASE + rights, 1u));
  for (var sq = 0; sq < 64; sq++) {
    let p = child_at(out, sq);
    if (p != 0u) {
      h ^= vec2<u32>(zobrist_key(p * 64u + u32(sq), 0u), zobrist_key(p * 64u + u32(sq), 1u));
    }
  }
  if (next_ep != NO_SQUARE) {
    let file = u32(next_ep & 7);
    h ^= vec2<u32>(zobrist_key(EP_KEY_BASE + file, 0u), zobrist_key(EP_KEY_BASE + file, 1u));
  }
  if (them == BLACK) {
    h ^= vec2<u32>(zobrist_key(SIDE_KEY, 0u), zobrist_key(SIDE_KEY, 1u));
  }

  let ep_field = select(u32(next_ep), 64u, next_ep == NO_SQUARE);
  children[out + 8u] = (them >> 3u) | (rights << 1u) | (ep_field << 8u) | (next_halfmoves << 16u);
  children[out + 9u] = next_fullmoves;
  children[out + 10u] = h.x;
  children[out + 11u] = h.y;
  children[out + 12u] = parent;
  children[out + 13u] = key;
  children[out + 14u] = 0u;
  children[out + 15u] = 0u;
}

// Insertion sort of a move list's keys, so they come out in MoveId order
fn sort_move_keys(out_base: u32, count: u32) {
  for (var i = 1u; i < count; i++) {
    let key = moves[out_base + 2u + i];
    var j = i;
    var shifting = true;
    for (var steps = 0u; steps < i; steps++) {
      if (shifting && moves[out_base + 1u + j] > key) {
        moves[out_base + 2u + j] = moves[out_base + 1u + j];
        j--;
      } else {
        shifting = false;
      }
    }
    moves[out_base + 2u + j] = key;
  }
}

@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn legal_moves(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.count) { return; }
  load_position(p * RECORD);
  let out_base = p * params.stride;
  let generated = generate(out_base);
  if (params.write_keys != 0u) { sort_move_keys(out_base, min(generated.count, MAX_MOVES)); }
  let check = is_attacked(find_king(turn), turn ^ BLACK, NO_TRIAL);
  moves[out_base] = generated.count;
  moves[out_base + 1u] = select(0u, 1u, check) | select(0u, 2u, generated.ep_legal);
}

// One invocation per parent: every legal child, at offsets[p] onward, in key order
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn expand_all(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.count) { return; }
  load_position(p * RECORD);
  let n = moves[p * params.stride];
  let first = offsets[p];
  for (var i = 0u; i < n; i++) {
    make_child((first + i) * RECORD, p, moves[p * params.stride + 2u + i]);
  }
}

// One invocation per request (parent index, move key): child i is the parent after the move
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn make_moves(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let parent = requests[2u * i];
  load_position(parent * RECORD);
  make_child(i * RECORD, parent, requests[2u * i + 1u]);
}

fn insufficient_material() -> bool {
  var pieces = 0u;
  var bishops = 0u;
  var knights = 0u;
  var light = 0u;
  for (var sq = 0; sq < 64; sq++) {
    let p = board_at(sq);
    if (p != 0u) {
      pieces++;
      if ((p & 7u) == KNIGHT) { knights++; }
      if ((p & 7u) == BISHOP) {
        bishops++;
        light += u32(((sq & 7) + (sq >> 3u)) & 1);
      }
    }
  }
  return pieces == 2u || (pieces == 3u && (bishops == 1u || knights == 1u)) || (pieces == bishops + 2u && (light == 0u || light == bishops));
}

// Compares hashes back to the last capture or pawn move through parent links, as isThreefold() does with records
fn threefold(p: u32) -> bool {
  let lo = positions[p * RECORD + 10u];
  let hi = positions[p * RECORD + 11u];
  var count = 1u;
  var earlier = positions[p * RECORD + 12u];
  for (var back = 1u; back <= halfmoves && earlier != NONE; back++) {
    if (positions[earlier * RECORD + 10u] == lo && positions[earlier * RECORD + 11u] == hi) { count++; }
    earlier = positions[earlier * RECORD + 12u];
  }
  return count >= 3u;
}

// Needs the move lists legal_moves wrote for the same positions; parent links must index this positions buffer
@compute @workgroup_size(${RULES_WORKGROUP_SIZE})
fn game_status(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= params.count) { return; }
  load_position(p * RECORD);
  let legal = moves[p * params.stride];
  let check = (moves[p * params.stride + 1u] & 1u) != 0u;
  var word = 0u;
  if (legal == 0u && check) {
    word = ${STATUS.checkmate}u;
  } else {
    var reasons = 0u;
    if (legal == 0u) { reasons |= ${STATUS.stalemate}u; }
    if (insufficient_material()) { reasons |= ${STATUS.insufficientMaterial}u; }
    if (threefold(p)) { reasons |= ${STATUS.threefold}u; }
    if (halfmoves >= 100u) { reasons |= ${STATUS.fiftyMove}u; }
    word = select(0u, ${STATUS.draw}u | reasons, reasons != 0u);
  }
  statuses[p] = word;
}
`;
