// The chess side of the PMCTS kernels, between lc0.wgsl and pmcts.wgsl

// Legal moves in key order; checkmate, stalemate and the draw rules end the game
fn expand_node(node: u32, out_base: u32) -> Expansion {
  load_position(node * RECORD);
  let generated = generate(out_base);
  let legal = min(generated.count, MAX_MOVES);
  sort_move_keys(out_base, legal);
  let check = is_attacked(find_king(turn), turn ^ BLACK, NO_TRIAL);
  let terminal = legal == 0u || insufficient_material() || threefold(node) || halfmoves >= 100u;
  return Expansion(legal, terminal, select(0.0, -1.0, legal == 0u && check));
}
