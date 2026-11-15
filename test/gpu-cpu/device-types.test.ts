/**
 * Type-level check (docs/MILESTONE2_GPU_SELECTION_SPEC.md §2): the DOM lib's WebGPU types are assignable to the structural types in src/gpu/device.ts
 *
 * The test config includes the DOM lib, whose WebGPU declarations come with TypeScript 7.0.2; @webgpu/types is deliberately not referenced
 * The assertions are checked by `npm run typecheck`; the runtime test only keeps the file from being empty
 */

import { expect, it } from 'vitest';

import type { GpuAdapterLike, GpuBufferLike, GpuDeviceLike, GpuLike } from '../../src/gpu/device.js';

function assignable<T>(value: T): T {
  return value;
}

it('accepts GPUDevice, GPU, GPUAdapter and GPUBuffer as the structural types', () => {
  const checks = [
    assignable<GpuDeviceLike>(null as unknown as GPUDevice),
    assignable<GpuLike>(null as unknown as GPU),
    assignable<GpuAdapterLike>(null as unknown as GPUAdapter),
    assignable<GpuBufferLike>(null as unknown as GPUBuffer),
  ];
  expect(checks).toHaveLength(4);
});
