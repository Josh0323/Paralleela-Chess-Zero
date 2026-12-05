// Perft on the GPU, one tree level per round: generate moves, prefix-sum the counts on the CPU, expand every child
// The last level only counts moves, so it needs no keys and no children

import type { Position } from '../../chess/mailbox/position.js';
import { createBuffer, readBuffer, upload, type GpuBufferLike } from '../device.js';
import { MOVE_LIST_WORDS, POSITION_WORDS, packPositions } from './layout.js';
import type { GpuChessRules } from './rules.js';

export async function gpuPerft(rules: GpuChessRules, root: Position, depth: number): Promise<number> {
  if (depth === 0) return 1;
  const device = rules.device;
  const owned: GpuBufferLike[] = [];
  const own = (buffer: GpuBufferLike): GpuBufferLike => {
    owned.push(buffer);
    return buffer;
  };
  try {
    let positions = own(upload(device, packPositions([root]), 'pcz-perft-level-0'));
    let count = 1;
    for (let level = 1; level < depth; level++) {
      const moves = own(createBuffer(device, count * MOVE_LIST_WORDS * 4, `pcz-perft-moves-${level}`));
      await rules.legalMoves(positions, count, moves);
      const lists = await readBuffer(device, moves, count * MOVE_LIST_WORDS);
      const offsets = new Uint32Array(count);
      let total = 0;
      for (let p = 0; p < count; p++) {
        offsets[p] = total;
        total += lists[p * MOVE_LIST_WORDS]!;
      }
      const children = own(createBuffer(device, total * POSITION_WORDS * 4, `pcz-perft-level-${level}`));
      await rules.expandAll(positions, count, moves, own(upload(device, offsets, `pcz-perft-offsets-${level}`)), children);
      positions = children;
      count = total;
    }
    const counts = own(createBuffer(device, count * 2 * 4, 'pcz-perft-counts'));
    await rules.legalMoves(positions, count, counts, 2);
    const words = await readBuffer(device, counts, count * 2);
    let nodes = 0;
    for (let p = 0; p < count; p++) nodes += words[2 * p]!;
    return nodes;
  } finally {
    for (const buffer of owned) buffer.destroy();
  }
}
