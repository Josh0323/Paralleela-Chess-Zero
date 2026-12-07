// Our kernels keep a single exit: on macOS 26.5 Apple's Metal compiler miscompiled early exits in the chess kernels and
// returned wrong moves (see src/gpu/chess/rules.wgsl), so no .wgsl file may use break, continue or switch

import { expect, it } from 'vitest';

interface NodeModules {
  readdirSync(path: string, options: { recursive: true }): string[];
  readFileSync(path: string, encoding: 'utf8'): string;
  fileURLToPath(url: URL): string;
}
const fs = (await import('node:' + 'fs')) as NodeModules;
const { fileURLToPath } = (await import('node:' + 'url')) as NodeModules;
const SRC = fileURLToPath(new URL('../src/', import.meta.url));

it('has no break, continue or switch outside comments in any .wgsl file', () => {
  const files = fs.readdirSync(SRC, { recursive: true }).filter((file) => file.endsWith('.wgsl'));
  expect(files.length).toBeGreaterThan(0);
  const found = files.flatMap((file) => {
    const code = fs.readFileSync(SRC + file, 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
    return [...code.matchAll(/\b(break|continue|switch)\b/g)].map((match) => `${file}: ${match[1]}`);
  });
  expect(found).toEqual([]);
});
