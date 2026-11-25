// Milestone 3 Step 0 batched-MCTS phase timing (test/mcts-bench/batched.mcts-bench.ts)
// Use `npm run bench:mcts`, which runs this config once per tier and run, each in its own process (scripts/bench-mcts.mjs)
// Neither `npm test`, `npm run test:gpu` nor `npm run bench:gpu-select` matches *.mcts-bench.ts, and this config matches nothing else,
// so the M2 benchmarks never pick it up and it never picks them up
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['test/mcts-bench/**/*.mcts-bench.ts'],
    pool: 'forks',
    fileParallelism: false,
    // The benchmark calls gc() before every measured repetition
    execArgv: ['--expose-gc'],
    testTimeout: 3_600_000,
    hookTimeout: 120_000,
  },
});
