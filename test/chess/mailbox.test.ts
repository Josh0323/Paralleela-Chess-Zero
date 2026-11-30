// The mailbox rules against CPW perft counts and, position by position, against chess.js on random games

import { Chess } from 'chess.js';
import { describe, expect, it } from 'vitest';

import {
  epCaptureLegal,
  inCheck,
  insufficientMaterial,
  keyFrom,
  keyPromotion,
  keyTo,
  legalMoveKeys,
  makeMove,
  moveKey,
  perft,
} from '../../src/chess/mailbox/movegen.js';
import { positionFromFen, positionToFen, squareName, type Position } from '../../src/chess/mailbox/position.js';
import { createRng } from '../../src/index.js';
import { structuralKey } from '../../src/gpu/move-key.js';
import { PERFT_POSITIONS } from '../fixtures/perft-positions.js';

const PROMOTION_LETTER = ['', '', 'n', 'b', 'r', 'q'];
const moveText = (key: number): string => squareName(keyFrom(key)) + squareName(keyTo(key)) + PROMOTION_LETTER[keyPromotion(key)]!;
const fenOf = (position: Position): string => positionToFen(position, epCaptureLegal(position));

describe('move keys', () => {
  it('match src/gpu/move-key.ts for every square pair and promotion', () => {
    for (let from = 0; from < 64; from++) {
      for (let to = 0; to < 64; to++) {
        for (const promotion of [0, 2, 3, 4, 5]) {
          const key = moveKey(from, to, promotion);
          expect(key).toBe(structuralKey(squareName(from) + squareName(to) + PROMOTION_LETTER[promotion]));
          expect([keyFrom(key), keyTo(key), keyPromotion(key)]).toEqual([from, to, promotion]);
        }
      }
    }
  });
});

describe('perft', () => {
  for (const position of PERFT_POSITIONS) {
    const counts = { ...Object.fromEntries(Object.entries(position.tallies).map(([d, t]) => [d, t.nodes])), ...position.nodes };
    for (const [depth, nodes] of Object.entries(counts)) {
      it(`${position.name} depth ${depth} = ${nodes}`, { timeout: 60_000 }, () => {
        expect(perft(positionFromFen(new Chess(position.fen).fen()), Number(depth))).toBe(nodes);
      });
    }
  }
});

describe('random games against chess.js', () => {
  it.each(PERFT_POSITIONS.map((position, i) => [position.name, position.fen, i] as const))('agree from %s', (_name, fen, i) => {
    const rng = createRng(4242 + i);
    for (let game = 0; game < 4; game++) {
      const chess = new Chess(fen);
      let position = positionFromFen(chess.fen());
      const ours: string[] = [];
      const theirs: string[] = [];
      for (let ply = 0; ply < 150; ply++) {
        expect(fenOf(position)).toBe(chess.fen());
        expect(inCheck(position)).toBe(chess.inCheck());
        expect(insufficientMaterial(position)).toBe(chess.isInsufficientMaterial());
        ours.push(`${position.hashLo}:${position.hashHi}`);
        theirs.push(chess.hash());
        const keys = legalMoveKeys(position);
        expect(keys.map(moveText)).toEqual(chess.moves({ verbose: true }).map((m) => m.lan).sort());
        if (keys.length === 0) break;
        const key = keys[Math.floor(rng() * keys.length)]!;
        const text = moveText(key);
        chess.move(text.length === 5 ? { from: text.slice(0, 2), to: text.slice(2, 4), promotion: text[4]! } : { from: text.slice(0, 2), to: text.slice(2, 4) });
        position = makeMove(position, key);
      }
      // Repetition depends only on which positions hash alike, so the two hash functions must partition positions identically
      for (let a = 0; a < ours.length; a++) {
        for (let b = a + 1; b < ours.length; b++) expect(ours[a] === ours[b]).toBe(theirs[a] === theirs[b]);
      }
    }
  });
});
