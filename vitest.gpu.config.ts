// Real-hardware WebGPU tests (docs/MILESTONE2_GPU_SELECTION_SPEC.md §8)
// Use `npm run test:gpu`, which runs this config once per hardware adapter with PCZ_GPU_ADAPTER=<dawn adapter name>
// The default `npm test` run never matches *.gpu-test.ts, so it stays GPU-free
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['test/gpu/**/*.gpu-test.ts'],
    pool: 'forks',
    // One file at a time, so files never compete for the adapter and timings stay comparable
    fileParallelism: false,
    // The lifetime tests force garbage collection around dawn.node objects
    execArgv: ['--expose-gc'],
    testTimeout: 600_000,
    hookTimeout: 120_000,
  },
});
