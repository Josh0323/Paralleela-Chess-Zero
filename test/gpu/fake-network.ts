// A deterministic stand-in for the lc0 network, on the GPU and on the CPU: logits in [−2, 2) and win, draw and loss
// probabilities, all a hash of each position's encoded planes and exact in float32, so both searches get the same outputs

import { BUFFER_USAGE, compileKernels, createBuffer, dispatch, type GpuDeviceLike } from '../../src/gpu/device.js';
import type { GpuPmctsNetwork } from '../../src/gpu/pmcts/search.js';
import { LC0_INPUT_SIZE, LC0_POLICY_SIZE, hash32 } from '../../src/index.js';

const FAKE_NETWORK_WGSL = `
override INPUT_SIZE: u32;
override POLICY_SIZE: u32;

@group(0) @binding(0) var<storage, read> planes: array<f32>;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> wdl: array<f32>;
@group(0) @binding(3) var<uniform> batch: vec4<u32>;

fn hash32(v: u32) -> u32 {
  var x = v;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= batch.x) { return; }
  var h = 0x811c9dc5u;
  for (var i = 0u; i < INPUT_SIZE; i++) {
    let bits = bitcast<u32>(planes[b * INPUT_SIZE + i]);
    if (bits != 0u) { h = hash32(h ^ hash32(i ^ bits)); }
  }
  for (var j = 0u; j < POLICY_SIZE; j++) {
    logits[b * POLICY_SIZE + j] = f32(hash32(h ^ (j * 0x9e3779b9u)) >> 8u) * 0.0000002384185791015625 - 2.0;
  }
  let w = f32((h >> 16u) & 255u) / 512.0;
  let l = f32(h >> 24u) / 512.0;
  wdl[b * 3u] = w;
  wdl[b * 3u + 1u] = 1.0 - w - l;
  wdl[b * 3u + 2u] = l;
}
`;

/** For GpuPmcts, with room for capacity positions per run */
export async function fakeGpuNetwork(device: GpuDeviceLike, capacity: number): Promise<GpuPmctsNetwork> {
  const { main } = await compileKernels(device, FAKE_NETWORK_WGSL, 'pcz-fake-network', ['main'], { INPUT_SIZE: LC0_INPUT_SIZE, POLICY_SIZE: LC0_POLICY_SIZE });
  const policy = createBuffer(device, capacity * LC0_POLICY_SIZE * 4, 'pcz-fake-logits');
  const wdl = createBuffer(device, capacity * 3 * 4, 'pcz-fake-wdl');
  const batch = createBuffer(device, 16, 'pcz-fake-batch', BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
  return {
    async run(planes, size) {
      device.queue.writeBuffer(batch, 0, new Uint8Array(Uint32Array.of(size, 0, 0, 0).buffer));
      await dispatch(device, main, Math.ceil(size / 64), [[0, planes], [1, policy], [2, wdl], [3, batch]]);
      return { policy, wdl };
    },
    dispose() {
      policy.destroy();
      wdl.destroy();
      batch.destroy();
    },
  };
}

/** For Lc0Evaluator, so ParticleMcts sees the same network */
export function fakeCpuNetwork() {
  return {
    async run(planes: Float32Array, batch: number) {
      const bits = new Uint32Array(planes.buffer, planes.byteOffset, planes.length);
      const policy = new Float32Array(batch * LC0_POLICY_SIZE);
      const wdl = new Float32Array(batch * 3);
      for (let b = 0; b < batch; b++) {
        let h = 0x811c9dc5;
        for (let i = 0; i < LC0_INPUT_SIZE; i++) {
          const x = bits[b * LC0_INPUT_SIZE + i]!;
          if (x !== 0) h = hash32((h ^ hash32((i ^ x) >>> 0)) >>> 0);
        }
        for (let j = 0; j < LC0_POLICY_SIZE; j++) {
          policy[b * LC0_POLICY_SIZE + j] = (hash32((h ^ Math.imul(j, 0x9e3779b9)) >>> 0) >>> 8) * 2 ** -22 - 2;
        }
        const w = ((h >>> 16) & 255) / 512;
        const l = (h >>> 24) / 512;
        wdl.set([w, 1 - w - l, l], b * 3);
      }
      return { policy, wdl };
    },
  };
}
