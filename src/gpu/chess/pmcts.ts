// Chess for the GPU PMCTS kernels: positions as layout.ts packs them, with the root's game history after the tree, so
// repetitions and the network's history planes see it

import { legalMoveKeys, makeMove } from '../../chess/mailbox/movegen.js';
import { positionFromFen, type Position } from '../../chess/mailbox/position.js';
import { moveIdOf, moveKeyOf, type ChessState } from '../../chess/state.js';
import { LC0_INPUT_SIZE } from '../../engine/lc0/encoding.js';
import { LC0_POLICY_SIZE } from '../../engine/lc0/policy.js';
import type { GpuPmctsGame } from '../pmcts/kernels.js';
import { FIELD, MAX_MOVES, MOVE_LIST_WORDS, NONE, POSITION_WORDS, packPosition } from './layout.js';
import { LC0_CONSTANTS, LC0_WGSL, lc0PolicyTable } from './lc0.js';
import chessPmctsWgsl from './pmcts.wgsl?raw';

export const CHESS_PMCTS: GpuPmctsGame<ChessState> = Object.freeze({
  name: 'chess',
  wgsl: LC0_WGSL + chessPmctsWgsl,
  constants: LC0_CONSTANTS,
  record: POSITION_WORDS,
  parentWord: FIELD.parent,
  moveWord: FIELD.move,
  maxMoves: MAX_MOVES,
  moveListWords: MOVE_LIST_WORDS,
  inputSize: LC0_INPUT_SIZE,
  policySize: LC0_POLICY_SIZE,
  // One per history step (lc0.wgsl's encode_planes)
  encodeInvocations: 8,
  policyTable: () => new Uint32Array(lc0PolicyTable().buffer),
  packRoot(root: ChessState, nodeCapacity: number) {
    const chain: Position[] = [positionFromFen(root.startFen)];
    const keys: number[] = [NONE];
    for (const id of root.history()) {
      keys.push(moveKeyOf(id));
      chain.push(makeMove(chain.at(-1)!, keys.at(-1)!));
    }
    const positions = new Uint32Array((nodeCapacity + chain.length - 1) * POSITION_WORDS);
    packPosition(chain.at(-1)!, positions, 0, chain.length > 1 ? nodeCapacity + chain.length - 2 : NONE, keys.at(-1)!);
    for (let k = 0; k < chain.length - 1; k++) {
      packPosition(chain[k]!, positions, (nodeCapacity + k) * POSITION_WORDS, k === 0 ? NONE : nodeCapacity + k - 1, keys[k]!);
    }
    return { positions, legalKeys: legalMoveKeys(chain.at(-1)!) };
  },
  moveId: moveIdOf,
});
