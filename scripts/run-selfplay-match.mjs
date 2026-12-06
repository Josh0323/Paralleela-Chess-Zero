// Bundles scripts/selfplay-match.ts with esbuild (Node can't resolve the sources' .js-to-.ts imports) and runs it
// Usage: node scripts/run-selfplay-match.mjs [--time 2] [--batch 32] [--out match-results] [--model <id>]

import { spawn } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const outfile = join(root, 'node_modules', '.cache', 'pcz-selfplay', 'selfplay-match.mjs');
await build({
  entryPoints: [join(root, 'scripts', 'selfplay-match.ts')],
  outfile,
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node22',
  external: ['onnxruntime-web', 'webgpu', 'chess.js'],
  logLevel: 'warning',
});
const child = spawn(process.execPath, [outfile, ...process.argv.slice(2)], { cwd: root, stdio: 'inherit' });
child.on('exit', (code) => process.exit(code ?? 1));
