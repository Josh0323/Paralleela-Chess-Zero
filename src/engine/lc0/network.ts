/**
 * The raw network behind the lc0 evaluator, independent of the inference runtime
 *
 * ONNX Runtime Web, ONNX Runtime Node and a future hand-written WebGPU network all implement Lc0Network
 * The ONNX Runtime adapter is typed structurally so this library never imports onnxruntime itself
 */

import { LC0_INPUT_PLANES } from './encoding.js';
import { Lc0Error } from './errors.js';
import { LC0_POLICY_SIZE } from './policy.js';

export interface Lc0NetworkOutput {
  /** batch × 1858 raw policy logits, legal or not */
  readonly policy: Float32Array;
  /** batch × 3 win, draw and loss probabilities for the side to move */
  readonly wdl: Float32Array;
  /** batch predicted plies left, or undefined when the network has no moves-left head */
  readonly movesLeft?: Float32Array;
}

export interface Lc0Network {
  /**
   * @param planes - batch × 112 × 8 × 8 input planes from encodeClassical112
   * @param batch - Number of positions in planes
   */
  run(planes: Float32Array, batch: number): Promise<Lc0NetworkOutput>;
  dispose?(): Promise<void>;
}

/** The parts of an onnxruntime InferenceSession this adapter uses */
export interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Readonly<Record<string, { readonly data: unknown }>>>;
  release?(): Promise<void>;
}

/** onnxruntime's Tensor constructor, from whichever runtime created the session */
export type OrtTensorConstructor = new (type: 'float32', data: Float32Array, dims: readonly number[]) => unknown;

/**
 * Wraps an ONNX Runtime session of a model converted with `lc0 leela2onnx`
 *
 * leela2onnx names the input /input/planes and the outputs /output/policy, /output/wdl and /output/mlh
 * Outputs are found by substring so renamed exports still work, and missing policy or WDL outputs fail at creation
 *
 * @throws Lc0Error with code 'invalid-network-output' when the session lacks a policy or WDL output
 */
export function createOrtNetwork(session: OrtSessionLike, Tensor: OrtTensorConstructor): Lc0Network {
  const input = session.inputNames[0];
  const find = (part: string): string | undefined => session.outputNames.find((name) => name.includes(part));
  const policyName = find('policy');
  const wdlName = find('wdl');
  const mlhName = find('mlh');
  if (input === undefined || policyName === undefined || wdlName === undefined) {
    throw new Lc0Error('invalid-network-output', `Model needs an input plus policy and wdl outputs, found outputs ${session.outputNames.join(', ')}`);
  }

  return {
    async run(planes, batch) {
      const results = await session.run({ [input]: new Tensor('float32', planes, [batch, LC0_INPUT_PLANES, 8, 8]) });
      const tensor = (name: string, perPosition: number): Float32Array => {
        const data = results[name]?.data;
        if (!(data instanceof Float32Array) || data.length !== batch * perPosition) {
          throw new Lc0Error('invalid-network-output', `Output ${name} is not ${batch} × ${perPosition} float32 values`);
        }
        return data;
      };
      const output = { policy: tensor(policyName, LC0_POLICY_SIZE), wdl: tensor(wdlName, 3) };
      return mlhName === undefined ? output : { ...output, movesLeft: tensor(mlhName, 1) };
    },
    async dispose() {
      await session.release?.();
    },
  };
}
