import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import { legalMoveKeys, makeMove } from '../../src/chess/mailbox/movegen.js';
import { positionFromFen } from '../../src/chess/mailbox/position.js';
import { POSITION_WORDS, packPosition, unpackPosition } from '../../src/gpu/chess/layout.js';
import { LC0_WGSL } from '../../src/gpu/chess/lc0.wgsl.js';
import { RULES_WGSL } from '../../src/gpu/chess/rules.wgsl.js';
import { PMCTS_WGSL } from '../../src/gpu/pmcts/pmcts.wgsl.js';
import { createRng } from '../../src/index.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';

describe('GPU position layout', () => {
  it('round-trips every field, and the stored hash matches the recomputed one', () => {
    const rng = createRng(7);
    const words = new Uint32Array(POSITION_WORDS);
    for (const fixture of PERFT_POSITIONS) {
      let position = positionFromFen(new Chess(fixture.fen).fen());
      for (let ply = 0; ply < 60; ply++) {
        packPosition(position, words, 0, ply, 12345);
        expect(unpackPosition(words, 0)).toEqual(position);
        const keys = legalMoveKeys(position);
        if (keys.length === 0) break;
        position = makeMove(position, keys[Math.floor(rng() * keys.length)]!);
      }
    }
  });
});

describe('rules kernel source', () => {
  // These constructs were miscompiled on Apple GPUs, see rules.wgsl.ts
  it.each([['rules', RULES_WGSL], ['lc0', LC0_WGSL], ['pmcts', PMCTS_WGSL]])('%s kernels have no break, continue or switch', (_name, source) => {
    expect(source.replace(/\/\/.*$/gm, '')).not.toMatch(/\b(break|continue|switch)\b/);
  });
});
