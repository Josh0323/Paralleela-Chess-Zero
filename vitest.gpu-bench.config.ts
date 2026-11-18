// P5 selection microbenchmark (docs/MILESTONE2_GPU_SELECTION_SPEC.md §10, §15)
// Use `npm run bench:gpu-select`, which runs this config once per hardware adapter with PCZ_GPU_ADAPTER=<dawn adapter name>
// Neither `npm test` nor `npm run test:gpu` matches *.gpu-bench.ts, so benchmarking never runs as part of a test suite
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['test/gpu-bench/**/*.gpu-bench.ts'],
    pool: 'forks',
    fileParallelism: false,
    // The benchmark calls gc() between warm-up and measured repetitions
    execArgv: ['--expose-gc'],
    testTimeout: 1_800_000,
    hookTimeout: 120_000,
  },
});
