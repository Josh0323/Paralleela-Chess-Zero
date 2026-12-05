// The DOM lib's WebGPU types fit the structural types in src/gpu/device.ts; npm run typecheck does the checking

import { expect, it } from 'vitest';

import type { GpuAdapterLike, GpuBufferLike, GpuDeviceLike, GpuLike } from '../src/gpu/device.js';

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
