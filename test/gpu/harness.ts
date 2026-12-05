// Device setup for the real-WebGPU suite; scripts/run-gpu-tests.mjs sets PCZ_GPU_ADAPTER and PCZ_GPU_BACKEND per adapter

import { acquireDevice, type AcquiredDevice, type GpuLike } from '../../src/gpu/device.js';

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
export const ADAPTER = env['PCZ_GPU_ADAPTER'];
export const BACKEND = env['PCZ_GPU_BACKEND'];
// dawn.node has no backend field on GPUAdapterInfo, so the backend is enforced by passing Dawn's backend= option
// scripts/run-gpu-tests.mjs keeps an identical copy
export const HARDWARE_BACKENDS: readonly string[] = Object.freeze(['d3d12', 'vulkan', 'metal']);

export interface DawnModule {
  create(options: string[]): GPU;
  globals: Record<string, unknown>;
}

export async function loadDawn(): Promise<DawnModule> {
  const specifier: string = 'webgpu';
  const dawn = (await import(specifier)) as DawnModule;
  Object.assign(globalThis, dawn.globals);
  return dawn;
}

// GPU tests fail rather than skip when the adapter is not configured
export function adapterFlags(): string[] {
  if (ADAPTER === undefined || ADAPTER === '') throw new Error('PCZ_GPU_ADAPTER is not set; GPU tests fail rather than skip (use npm run test:gpu)');
  if (BACKEND === undefined || !HARDWARE_BACKENDS.includes(BACKEND)) {
    throw new Error(`PCZ_GPU_BACKEND is ${BACKEND === undefined ? 'not set' : `"${BACKEND}"`}; it must be one of ${HARDWARE_BACKENDS.join(', ')} (use npm run test:gpu)`);
  }
  return [`adapter=${ADAPTER}`, `backend=${BACKEND}`];
}

export async function acquire(dawn: DawnModule): Promise<AcquiredDevice> {
  return acquireDevice(dawn.create(adapterFlags()) as unknown as GpuLike);
}
