// Phase B evaluation with live Lc0 inference (test/phase-b-eval/live.eval.ts)
// Use `node scripts/eval-phase-b.mjs`, which runs this config once per process (validate, then each timing run)
// Neither `npm test`, `npm run test:gpu`, nor the Phase A evaluation config matches test/phase-b-eval, and this config matches nothing else
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['test/phase-b-eval/**/*.eval.ts'],
    pool: 'forks',
    fileParallelism: false,
    // The timing mode calls gc() before every measured search
    execArgv: ['--expose-gc'],
    testTimeout: 7_200_000,
    hookTimeout: 300_000,
  },
});
