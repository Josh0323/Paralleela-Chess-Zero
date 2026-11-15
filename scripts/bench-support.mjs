// Helpers for scripts/bench-gpu-select.mjs (docs/MILESTONE2_GPU_SELECTION_SPEC.md §15.7): the --out argument, the no-overwrite copy of
// the combined report, and Git provenance. None of them touches the GPU or the measurement; test/gpu-cpu/bench-support.test.ts covers them

import { spawnSync } from 'node:child_process';
import { constants, copyFileSync, existsSync, lstatSync, mkdirSync, readFileSync, readlinkSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join, resolve } from 'node:path';

/**
 * Parses `--out <file>` or `--out=<file>` from argv
 *
 * Returns { path: null } without the flag, { path } with a usable value, or { error } when the value is missing or empty, looks like
 * another flag, or --out is given more than once. The caller exits before doing any work when error is set
 */
export function parseOutArg(argv, cwd = process.cwd()) {
  const uses = argv.map((a, i) => ({ a, i })).filter(({ a }) => a === '--out' || a.startsWith('--out='));
  if (uses.length === 0) return { path: null };
  if (uses.length > 1) return { error: '--out was given more than once' };
  const { a, i } = uses[0];
  const value = a === '--out' ? argv[i + 1] : a.slice('--out='.length);
  if (value === undefined || value.trim() === '' || value.startsWith('-')) return { error: '--out needs a file path, e.g. --out docs/benchmarks/NEW_REPORT.json' };
  return { path: resolve(cwd, value) };
}

/**
 * Copies from to `to` only if `to` does not exist, atomically with respect to that check (COPYFILE_EXCL)
 *
 * Returns { copied: true } or { copied: false, error }; an existing file is never replaced
 */
export function copyNoOverwrite(from, to) {
  try {
    mkdirSync(dirname(to), { recursive: true });
    copyFileSync(from, to, constants.COPYFILE_EXCL);
    return { copied: true };
  } catch (error) {
    const code = error?.code;
    return { copied: false, error: code === 'EEXIST' ? `${to} already exists; it was not overwritten` : `copy to ${to} failed: ${String(error?.message ?? error)}` };
  }
}

const sha256 = (data) => createHash('sha256').update(data).digest('hex');

/**
 * Git provenance of the working tree at root
 *
 * - head: `git rev-parse HEAD`; branch: the symbolic name, or 'HEAD' when detached
 * - changed paths: tracked paths whose working-tree content differs from HEAD (`git diff HEAD --name-only --no-renames`, so the index
 *   state does not matter), plus untracked files not excluded by .gitignore (`git ls-files --others --exclude-standard`)
 * - dirty: true when there is at least one changed path
 * - files: each changed path, sorted by code unit, with the SHA-256 of its working-tree bytes ('deleted' when absent; a symbolic link
 *   hashes its target text)
 * - fingerprint: SHA-256 over "<path>\t<sha256 or deleted>\n" for every file, so it depends only on HEAD's diff to the working tree, not
 *   on timestamps, the index or the order Git lists paths in. It is 'clean' when nothing changed
 *
 * Ignored files (node_modules, dist, the report cache) are not covered; package-lock.json is tracked, so dependency changes are
 * Never throws: when git is unavailable or root is not a repository, returns { available: false, error }
 */
export function gitProvenance(root) {
  const git = (args) => {
    const r = spawnSync('git', ['-C', root, '-c', 'core.quotePath=false', ...args], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
    if (r.error || r.status !== 0) throw new Error(`git ${args.join(' ')} failed: ${String(r.error?.message ?? r.stderr ?? '').trim().slice(0, 300)}`);
    return r.stdout;
  };
  try {
    const top = git(['rev-parse', '--show-toplevel']).trim();
    const head = git(['rev-parse', 'HEAD']).trim();
    const branch = git(['rev-parse', '--abbrev-ref', 'HEAD']).trim();
    const split = (out) => out.split('\0').filter(Boolean);
    const paths = [...new Set([...split(git(['diff', 'HEAD', '--name-only', '--no-renames', '-z'])), ...split(git(['ls-files', '--others', '--exclude-standard', '-z']))])];
    paths.sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
    const files = paths.map((path) => {
      const full = join(top, path);
      if (!existsSync(full) && !isLink(full)) return { path, sha256: 'deleted' };
      const stat = lstatSync(full);
      return { path, sha256: stat.isSymbolicLink() ? sha256(readlinkSync(full)) : stat.isFile() ? sha256(readFileSync(full)) : 'not-a-file' };
    });
    const fingerprint = files.length === 0 ? 'clean' : `sha256:${sha256(files.map((f) => `${f.path}\t${f.sha256}\n`).join(''))}`;
    return { available: true, head, branch, dirty: files.length > 0, changedFiles: files.length, fingerprint, files };
  } catch (error) {
    return { available: false, error: String(error?.message ?? error) };
  }
}

function isLink(path) {
  try {
    return lstatSync(path).isSymbolicLink();
  } catch {
    return false;
  }
}
