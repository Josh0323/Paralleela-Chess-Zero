/**
 * EXP-1 (docs/MILESTONE2_GPU_SELECTION_SPEC.md §1, §9.1): the GPU module stays internal
 *
 * Nothing from src/gpu is reachable from the package entry, and no module outside src/gpu, nor in app/, references it by a static,
 * type-only, re-export, side-effect, dynamic, require or worker-URL import. A dynamic import whose target is not a literal fails too
 */

import { describe, expect, it } from 'vitest';

import * as pkg from '../../src/index.js';
import * as device from '../../src/gpu/device.js';
import * as errors from '../../src/gpu/errors.js';
import * as select from '../../src/gpu/select.js';
import * as upload from '../../src/gpu/upload.js';
import * as layout from '../../src/gpu/layout.js';
import * as moveKey from '../../src/gpu/move-key.js';
import * as selectWgsl from '../../src/gpu/select.wgsl.js';
import * as snapshot from '../../src/gpu/snapshot.js';
import * as tables from '../../src/gpu/tables.js';

// Node's fs, loaded the way test/mcts/encapsulation.test.ts does, since the test config has no Node typings
interface FileSystem {
  readFileSync(path: URL, encoding: 'utf8'): string;
  readdirSync(path: URL, options: { recursive: true }): string[];
}
const { readFileSync, readdirSync } = (await import('node:' + 'fs')) as FileSystem;

const SRC_GPU = new URL('../../src/gpu', import.meta.url);

/**
 * Every module reference in a source text: static imports and re-exports (`from '…'`, including `import type` and multi-line lists),
 * side-effect imports (`import '…'`), dynamic imports with a literal argument, `require('…')`, `new URL('…', import.meta.url)` (Vite
 * workers and assets), triple-slash references and HTML `src` attributes. `nonLiteralDynamic` counts `import(…)` calls whose argument is
 * not a plain string literal, which cannot be checked statically. Comments are not stripped, so a commented-out reference also counts
 */
export function moduleReferences(text: string): { specifiers: string[]; nonLiteralDynamic: number } {
  const patterns = [
    /\bfrom\s*(['"])([^'"\n]+)\1/g,
    /\bimport\s*(['"])([^'"\n]+)\1/g,
    /\bimport\s*\(\s*(['"`])([^'"`\n$]+)\1\s*[,)]/g,
    /\brequire\s*\(\s*(['"`])([^'"`\n$]+)\1\s*\)/g,
    /\bnew\s+URL\s*\(\s*(['"`])([^'"`\n$]+)\1\s*,\s*import\.meta\.url/g,
    /\/\/\/\s*<reference\s+(?:path|types)\s*=\s*(['"])([^'"\n]+)\1/g,
    /<script\b[^>]*\bsrc\s*=\s*(['"])([^'"\n]+)\1/g,
  ];
  const specifiers = patterns.flatMap((re) => [...text.matchAll(re)].map((m) => m[2]!));
  const dynamicCalls = [...text.matchAll(/\bimport\s*\(/g)].length;
  const literalDynamic = [...text.matchAll(patterns[2]!)].length;
  return { specifiers, nonLiteralDynamic: dynamicCalls - literalDynamic };
}

/** True when the specifier, written in the file at fileUrl, resolves to src/gpu or a file inside it, or names a gpu build path */
export function reachesGpu(specifier: string, fileUrl: URL): boolean {
  if (specifier.startsWith('./') || specifier.startsWith('../')) {
    const target = new URL(specifier, fileUrl).pathname.toLowerCase().replace(/\/+$/, '');
    const gpu = SRC_GPU.pathname.toLowerCase();
    return target === gpu || target.startsWith(`${gpu}/`);
  }
  // Bare, absolute and package self-references: any src/gpu or dist/gpu path, or a root-relative /gpu path
  return /(^|\/)(src|dist)\/gpu(\/|$)/i.test(specifier) || /^\/(?:.*\/)?gpu(\/|$)/i.test(specifier);
}

describe('EXP-1: the GPU module is not exported', () => {
  it('exports no src/gpu symbol from the package entry', () => {
    const names = [device, errors, layout, moveKey, select, selectWgsl, snapshot, tables, upload].flatMap((module) => Object.keys(module));
    expect(names.length).toBeGreaterThan(10);
    for (const name of names) expect(name in pkg, name).toBe(false);
  });

  it('the reference detector finds static, type-only, re-export, side-effect, dynamic, require and worker references', () => {
    const file = new URL('../../src/search/example.ts', import.meta.url);
    const app = new URL('../../app/engine/example.ts', import.meta.url);
    const hits = [
      [`import { GpuSelector } from '../gpu/select.js';`, file],
      [`import type { IndexedTree } from "../gpu/snapshot.js";`, file],
      [`import {\n  a,\n  b,\n} from '../gpu/layout.js';`, file],
      [`export * from '../gpu/tables.js';`, file],
      [`export { x } from '../gpu';`, file],
      [`import '../gpu/device.js';`, file],
      [`import'../gpu/device.js';`, file],
      [`const m = await import('../gpu/select.js');`, file],
      [`const m = await import(\`../gpu/select.js\`);`, file],
      [`const m = await import(\n  '../gpu/select.js'\n);`, file],
      [`const m = require('../gpu/select.js');`, file],
      [`new Worker(new URL('../../src/gpu/worker.ts', import.meta.url));`, app],
      [`import { a } from '../../src/gpu/select.js';`, app],
      [`import { a } from 'paralleela-chess-zero/dist/gpu/select.js';`, app],
      [`import { a } from '/src/gpu/select.ts';`, app],
      [`import { a } from './gpu/select.js';`, new URL('../../src/index.ts', import.meta.url)],
    ] as const;
    for (const [text, at] of hits) {
      const { specifiers } = moduleReferences(text);
      expect(specifiers.length, text).toBeGreaterThan(0);
      expect(specifiers.some((s) => reachesGpu(s, at)), text).toBe(true);
    }
    const misses = [`import { a } from '../search/gpu-free.js';`, `import './gpus/x.js';`, `import('./gpuish.js');`, `import { a } from './gpu/x.js';`];
    for (const text of misses) expect(moduleReferences(text).specifiers.some((s) => reachesGpu(s, file)), text).toBe(false);
    expect(moduleReferences('const m = await import(name);').nonLiteralDynamic).toBe(1);
    expect(moduleReferences("const m = await import(`./${name}.js`);").nonLiteralDynamic).toBe(1);
    expect(moduleReferences("const m = await import('./a.js');").nonLiteralDynamic).toBe(0);
  });

  it('has no reference to src/gpu in any source file outside src/gpu, nor in app/, and no unverifiable dynamic import', () => {
    let checked = 0;
    for (const [dir, prefix] of [[new URL('../../src/', import.meta.url), 'src/'], [new URL('../../app/', import.meta.url), 'app/']] as const) {
      const files = readdirSync(dir, { recursive: true })
        .map((f) => f.replaceAll('\\', '/'))
        .filter((f) => /\.([cm]?[jt]sx?|html)$/.test(f) && !/^gpu\//.test(f) && !/(^|\/)node_modules\//.test(f));
      expect(files.length).toBeGreaterThan(0);
      for (const file of files) {
        const at = new URL(file, dir);
        const { specifiers, nonLiteralDynamic } = moduleReferences(readFileSync(at, 'utf8'));
        expect(specifiers.filter((s) => reachesGpu(s, at)), `${prefix}${file}`).toEqual([]);
        expect(nonLiteralDynamic, `${prefix}${file}: import() with a non-literal argument`).toBe(0);
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(20);
  });
});
