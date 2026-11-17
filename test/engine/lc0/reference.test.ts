/**
 * Checks the lc0 evaluator against lc0's own output for the same network (test/fixtures/lc0-reference.ts)
 *
 * Needs the ONNX model at app/public/models/t1-256x10.onnx (the "t1-256x10-distilled" entry of app/public/models.json)
 * The suite is skipped when the file is missing, since models are not committed; a file that fails to load fails the run
 *
 * Raw outputs are compared at lc0's print precision, with lc0's FastExp and 16-bit prior storage reproduced
 * so its rounding does not hide or fake a difference; the evaluator's exact priors are checked separately
 */

import { describe, expect, it } from 'vitest';

import {
  ChessState,
  Lc0Evaluator,
  createOrtNetwork,
  encodeClassical112,
  lc0PolicyIndex,
  positionFens,
  type Lc0Network,
  type OrtSessionLike,
  type OrtTensorConstructor,
} from '../../../src/index.js';
import { LC0_REFERENCE_POSITIONS, type Lc0ReferencePosition } from '../../fixtures/lc0-reference.js';
import { lc0Priors } from '../../helpers/lc0-numerics.js';

// Node's types are deliberately left out of tsconfig (see the onnxruntime-node note below), so these use variable specifiers too
interface NodeFs {
  existsSync(path: string): boolean;
}
interface NodeUrl {
  fileURLToPath(url: URL): string;
}
const NODE_FS = 'node:fs';
const NODE_URL = 'node:url';
const { existsSync } = (await import(NODE_FS)) as NodeFs;
const { fileURLToPath } = (await import(NODE_URL)) as NodeUrl;

// fileURLToPath gives a native path; URL.pathname gives /C:/... on Windows, which ONNX Runtime cannot open
const MODEL_PATH = fileURLToPath(new URL('../../../app/public/models/t1-256x10.onnx', import.meta.url));

// lc0 prints percent to 0.01 and the value to 1e-5; the margins add float32 differences between lc0's BLAS and ONNX Runtime
const TOLERANCE = { percent: 0.006, value: 3e-5, movesLeft: 0.06, draw: 0.005 };

// onnxruntime-node's declarations need Node's Buffer type, which this project deliberately leaves out of tsconfig,
// so the module is imported through a variable specifier and typed by the structural interfaces the adapter accepts
interface OrtNode {
  readonly InferenceSession: { create(path: string): Promise<OrtSessionLike> };
  readonly Tensor: OrtTensorConstructor;
}
const ORT_NODE = 'onnxruntime-node';
const ort = (await import(ORT_NODE)) as OrtNode;

// Skipped only when the model is absent; a model that is present but fails to load fails the file instead of skipping it
const network: Lc0Network | undefined = existsSync(MODEL_PATH)
  ? createOrtNetwork(await ort.InferenceSession.create(MODEL_PATH), ort.Tensor)
  : undefined;

interface Measured {
  readonly maxPercentError: number;
  readonly valueError: number;
  readonly drawError: number;
  readonly movesLeftError: number;
}

async function measure(net: Lc0Network, position: Lc0ReferencePosition): Promise<Measured> {
  const state = ChessState.fromSnapshot({ startFen: position.fen, moves: position.moves });
  const output = await net.run(encodeClassical112(positionFens(state)), 1);
  const indices = state.legalMoves().map((move) => lc0PolicyIndex(move, state.sideToMove));
  const priors = new Map(lc0Priors(output.policy, indices).map((p, i) => [indices[i]!, p]));
  const [w, d, l] = output.wdl;
  return {
    maxPercentError: Math.max(...position.policy.map((entry) => Math.abs(100 * priors.get(entry.index)! - entry.percent))),
    valueError: Math.abs(w! - l! - position.value),
    drawError: Math.abs(d! - position.draw),
    movesLeftError: Math.abs(output.movesLeft![0]! - position.movesLeft),
  };
}

describe.skipIf(network === undefined)(`lc0 reference outputs (${MODEL_PATH})`, () => {
  const net = network!;

  for (const position of LC0_REFERENCE_POSITIONS.filter((p) => p.knownDifference === undefined)) {
    it(`matches lc0: ${position.name}`, async () => {
      const measured = await measure(net, position);
      expect(measured.maxPercentError).toBeLessThanOrEqual(TOLERANCE.percent);
      expect(measured.valueError).toBeLessThanOrEqual(TOLERANCE.value);
      expect(measured.drawError).toBeLessThanOrEqual(TOLERANCE.draw);
      expect(measured.movesLeftError).toBeLessThanOrEqual(TOLERANCE.movesLeft);
    });
  }

  for (const position of LC0_REFERENCE_POSITIONS.filter((p) => p.knownDifference !== undefined)) {
    it(`differs from lc0 as documented: ${position.name}`, async () => {
      // If this starts matching, the known difference is gone and the fixture note should be removed
      const measured = await measure(net, position);
      expect(measured.maxPercentError).toBeGreaterThan(1);
    });
  }

  it('gives exact-softmax priors within 0.1 points of lc0 and batches identically to single calls', async () => {
    const positions = LC0_REFERENCE_POSITIONS.filter((p) => p.knownDifference === undefined);
    const states = positions.map((p) => ChessState.fromSnapshot({ startFen: p.fen, moves: p.moves }));
    const evaluator = new Lc0Evaluator(net);
    const batched = await evaluator.evaluate(states);
    for (const [i, state] of states.entries()) {
      const reference = positions[i]!;
      const single = (await evaluator.evaluate([state]))[0]!;
      const lc0Percent = new Map(reference.policy.map((entry) => [entry.index, entry.percent]));
      for (const move of state.legalMoves()) {
        const prior = batched[i]!.priors.get(move.id)!;
        expect(Math.abs(100 * prior - lc0Percent.get(lc0PolicyIndex(move, state.sideToMove))!), `${reference.name} ${move.id}`).toBeLessThan(0.1);
        expect(prior).toBeCloseTo(single.priors.get(move.id)!, 5);
      }
      expect(batched[i]!.wdl.w - batched[i]!.wdl.l).toBeCloseTo(reference.value, 4);
    }
  });
});
