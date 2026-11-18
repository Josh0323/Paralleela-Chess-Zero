/**
 * Runner hygiene (docs/MILESTONE2_GPU_SELECTION_SPEC.md §8, §15.7): the benchmark's --out handling and Git provenance
 * (scripts/bench-support.mjs), and the §8 backend allowlist shared by scripts/run-gpu-tests.mjs and test/gpu/harness.ts
 *
 * Nothing here touches a GPU. The CLI cases exit before adapters are listed or the report cache is created
 */

import { describe, expect, it } from 'vitest';

import { HARDWARE_BACKENDS } from '../gpu/harness.js';

// Node modules loaded the way test/mcts/encapsulation.test.ts does, since the test config has no Node typings
interface FileSystem {
  readFileSync(path: string | URL, encoding: 'utf8'): string;
  writeFileSync(path: string, data: string): void;
  mkdtempSync(prefix: string): string;
  rmSync(path: string, options: { recursive: true; force: true }): void;
  existsSync(path: string): boolean;
}
interface ChildProcess {
  spawnSync(command: string, args: string[], options: { cwd?: string; encoding: 'utf8' }): { status: number | null; stdout: string; stderr: string };
}
const fs = (await import('node:' + 'fs')) as FileSystem;
const { spawnSync } = (await import('node:' + 'child_process')) as ChildProcess;
const { tmpdir } = (await import('node:' + 'os')) as { tmpdir(): string };
const proc = (globalThis as unknown as { process: { execPath: string; cwd(): string } }).process;

interface OutArg {
  readonly path?: string | null;
  readonly error?: string;
}
interface Provenance {
  readonly available: boolean;
  readonly head?: string;
  readonly branch?: string;
  readonly dirty?: boolean;
  readonly changedFiles?: number;
  readonly fingerprint?: string;
  readonly files?: readonly { path: string; sha256: string }[];
  readonly error?: string;
}
interface BenchSupport {
  parseOutArg(argv: string[], cwd?: string): OutArg;
  copyNoOverwrite(from: string, to: string): { copied: boolean; error?: string };
  gitProvenance(root: string): Provenance;
}
const specifier: string = '../../scripts/bench-support.mjs';
const support = (await import(specifier)) as BenchSupport;

const ROOT = decodeURIComponent(new URL('../../', import.meta.url).pathname).replace(/^\/([A-Za-z]:)/, '$1');
const BENCH = `${ROOT}scripts/bench-gpu-select.mjs`;

function tempDir(): string {
  return fs.mkdtempSync(`${tmpdir()}/pcz-bench-support-`);
}

describe('--out argument (§15.7)', () => {
  it('parses a path in either form, and is null without the flag', () => {
    expect(support.parseOutArg([]).path).toBeNull();
    expect(support.parseOutArg(['--other']).path).toBeNull();
    const a = support.parseOutArg(['--out', 'r.json'], ROOT);
    const b = support.parseOutArg(['--out=r.json'], ROOT);
    expect(a.error).toBeUndefined();
    expect(a.path).toBe(b.path);
    expect(a.path).toMatch(/r\.json$/);
  });

  it.each([[['--out']], [['--out', '']], [['--out', '  ']], [['--out', '--other']], [['--out=']], [['--out', 'a.json', '--out', 'b.json']]])(
    'rejects %j',
    (argv) => {
      const r = support.parseOutArg(argv);
      expect(r.error).toEqual(expect.any(String));
      expect(r.path).toBeUndefined();
    },
  );

  it('the benchmark runner exits 2, before any work, when --out has no value', () => {
    const r = spawnSync(proc.execPath, [BENCH, '--out'], { cwd: ROOT, encoding: 'utf8' });
    expect(r.status).toBe(2);
    expect(r.stderr).toContain('--out needs a file path');
    expect(r.stdout).not.toContain('===');
  });

  it('the benchmark runner exits 2, before any work, when the --out file already exists', () => {
    const r = spawnSync(proc.execPath, [BENCH, '--out', 'package.json'], { cwd: ROOT, encoding: 'utf8' });
    expect(r.status).toBe(2);
    expect(r.stderr).toContain('already exists');
  });
});

describe('copyNoOverwrite', () => {
  it('copies to a new path, and never replaces an existing file', () => {
    const dir = tempDir();
    try {
      fs.writeFileSync(`${dir}/a.json`, 'first');
      expect(support.copyNoOverwrite(`${dir}/a.json`, `${dir}/sub/out.json`)).toEqual({ copied: true });
      expect(fs.readFileSync(`${dir}/sub/out.json`, 'utf8')).toBe('first');
      fs.writeFileSync(`${dir}/b.json`, 'second');
      const again = support.copyNoOverwrite(`${dir}/b.json`, `${dir}/sub/out.json`);
      expect(again.copied).toBe(false);
      expect(again.error).toContain('already exists');
      expect(fs.readFileSync(`${dir}/sub/out.json`, 'utf8')).toBe('first');
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('gitProvenance', () => {
  it('reports HEAD, branch and a stable fingerprint for this repository', () => {
    const a = support.gitProvenance(ROOT);
    const b = support.gitProvenance(ROOT);
    expect(a.available, a.error).toBe(true);
    expect(a.head).toMatch(/^[0-9a-f]{40}$/);
    expect(a.branch).toEqual(expect.any(String));
    expect(a.fingerprint).toBe(b.fingerprint);
    expect(a.dirty).toBe(a.fingerprint !== 'clean');
    expect(a.changedFiles).toBe(a.files!.length);
  });

  it('tracks content changes and untracked files, independently of the index', () => {
    const dir = tempDir();
    const git = (...args: string[]) => {
      const r = spawnSync('git', ['-C', dir, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'core.autocrlf=false', ...args], { encoding: 'utf8' });
      expect(r.status, `git ${args.join(' ')}: ${r.stderr}`).toBe(0);
    };
    try {
      git('init', '-q');
      fs.writeFileSync(`${dir}/a.txt`, 'one\n');
      fs.writeFileSync(`${dir}/.gitignore`, 'ignored.txt\n');
      git('add', '.');
      git('commit', '-q', '-m', 'init');
      const clean = support.gitProvenance(dir);
      expect([clean.dirty, clean.fingerprint, clean.changedFiles]).toEqual([false, 'clean', 0]);

      fs.writeFileSync(`${dir}/ignored.txt`, 'x');
      expect(support.gitProvenance(dir).fingerprint).toBe('clean');

      fs.writeFileSync(`${dir}/a.txt`, 'two\n');
      const modified = support.gitProvenance(dir);
      expect(modified.dirty).toBe(true);
      expect(modified.fingerprint).toMatch(/^sha256:[0-9a-f]{64}$/);
      git('add', 'a.txt');
      expect(support.gitProvenance(dir).fingerprint).toBe(modified.fingerprint);

      fs.writeFileSync(`${dir}/a.txt`, 'three\n');
      expect(support.gitProvenance(dir).fingerprint).not.toBe(modified.fingerprint);
      fs.writeFileSync(`${dir}/a.txt`, 'two\n');
      expect(support.gitProvenance(dir).fingerprint).toBe(modified.fingerprint);

      fs.writeFileSync(`${dir}/new.txt`, 'n');
      const untracked = support.gitProvenance(dir);
      expect(untracked.files!.map((f) => f.path)).toEqual(['a.txt', 'new.txt']);
      expect(untracked.fingerprint).not.toBe(modified.fingerprint);

      git('rm', '-q', '--cached', 'a.txt');
      fs.rmSync(`${dir}/a.txt`, { recursive: true, force: true });
      expect(support.gitProvenance(dir).files).toContainEqual({ path: 'a.txt', sha256: 'deleted' });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('is unavailable, without throwing, outside a repository', () => {
    const dir = tempDir();
    try {
      const p = support.gitProvenance(dir);
      expect(p.available).toBe(false);
      expect(p.error).toEqual(expect.any(String));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('§8 hardware backend allowlist', () => {
  it('the GPU runner and the test harness use the same allowlist: d3d12, vulkan, metal', () => {
    expect([...HARDWARE_BACKENDS]).toEqual(['d3d12', 'vulkan', 'metal']);
    const runner = fs.readFileSync(`${ROOT}scripts/run-gpu-tests.mjs`, 'utf8');
    const m = /const HARDWARE_BACKENDS = (\[[^\]]*\]);/.exec(runner);
    expect(m, 'HARDWARE_BACKENDS in the runner').not.toBeNull();
    expect(JSON.parse(m![1]!.replaceAll("'", '"'))).toEqual([...HARDWARE_BACKENDS]);
    expect(runner).toContain("status: 'REJECTED_BACKEND'");
    expect(runner).toContain('PCZ_GPU_BACKEND: backend');
  });
});
