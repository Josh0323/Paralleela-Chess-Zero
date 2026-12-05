// Connect 4 for the GPU PMCTS kernels. A position is RECORD u32 words, written and read identically by pmcts.wgsl:
//   0–6  column c: bit r set when the disc in row r (from the bottom) is the first player's, and its height from bit 8
//   7    plies played
//   8    1 when the move that led here made four in a row
//   9    index of the parent position, or NONE
//   10   the column of the move that led here, from 0, or NONE

import { CONNECT4_INPUT_SIZE } from '../../connect4/evaluator.js';
import { COLUMNS, ROWS, type Connect4State } from '../../connect4/state.js';
import { NONE } from '../chess/layout.js';
import { RULES_WORKGROUP_SIZE } from '../chess/rules.js';
import type { GpuPmctsGame } from '../pmcts/kernels.js';
import connect4Wgsl from './pmcts.wgsl?raw';

const RECORD = 11;
const MOVE_LIST = 2 + COLUMNS;

export const CONNECT4_PMCTS: GpuPmctsGame<Connect4State> = Object.freeze({
  name: 'connect4',
  wgsl: connect4Wgsl,
  constants: Object.freeze({ WORKGROUP_SIZE: RULES_WORKGROUP_SIZE, RECORD, MOVE_LIST, COLUMNS, ROWS }),
  record: RECORD,
  parentWord: 9,
  moveWord: 10,
  maxMoves: COLUMNS,
  moveListWords: MOVE_LIST,
  inputSize: CONNECT4_INPUT_SIZE,
  policySize: COLUMNS,
  encodeInvocations: 1,
  packRoot(root: Connect4State, nodeCapacity: number) {
    const positions = new Uint32Array(nodeCapacity * RECORD);
    for (let column = 0; column < COLUMNS; column++) {
      let word = 0;
      for (let row = 0; row < ROWS; row++) {
        const disc = root.cell(column, row);
        if (disc !== null) word = (word & 255) | ((row + 1) << 8) | (disc === 'w' ? 1 << row : 0);
      }
      positions[column] = word;
    }
    const last = root.history().at(-1);
    positions.set([root.ply, 0, NONE, last === undefined ? NONE : Number(last) - 1], 7);
    return { positions, legalKeys: root.legalMoveIds().map((move) => Number(move) - 1) };
  },
  moveId: (key: number) => String(key + 1),
});
