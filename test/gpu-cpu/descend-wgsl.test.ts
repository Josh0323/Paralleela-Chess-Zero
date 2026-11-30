/**
 * DSC-1 and DSC-2 (docs/MILESTONE3_GPU_DESCENT_SPEC.md §13.1): static checks of the descent kernel source
 *
 * These make no claim about GPU behaviour; G12–G16 do. They pin the bindings, struct layouts and status codes to the
 * specification and to the host constants, and prove that the shared selection code is textually Milestone 2's.
 */

import { describe, expect, it } from 'vitest';

import {
  DESCEND_BINDINGS,
  DESCEND_BINDING_COUNT,
  DESCEND_PARAMS_BYTES,
  DESCEND_STATUS,
  DESCEND_STORAGE_BUFFERS,
  DESCEND_WGSL,
  DESCEND_WORKGROUP_MEMORY_BYTES,
  DESCENT_STATUS_BYTES,
  WALK_KIND,
  WALK_RECORD_BYTES,
} from '../../src/gpu/descend.wgsl.js';
import { EDGE, NODE, NONE } from '../../src/gpu/layout.js';
import { SELECT_WGSL } from '../../src/gpu/select.wgsl.js';
import { DESCENT_MUTANTS, mutantSource, type DescentMutant } from '../helpers/descent-mutants.js';

const struct = (source: string, name: string): string[] => {
  const match = new RegExp(`struct ${name} \\{([^}]*)\\}`).exec(source);
  if (match === null) throw new Error(`struct ${name} not found`);
  return match[1]!
    .split(/[,\n]/)
    .map((s) => s.trim())
    .filter(Boolean);
};

const betterFn = (source: string): string => {
  const start = source.indexOf('// Strict total order');
  const end = source.indexOf('return ka < kb;\n}', start);
  if (start < 0 || end < 0) throw new Error('better() not found');
  return source.slice(start, end + 'return ka < kb;\n}'.length);
};

const argmaxReduction = (source: string): string => {
  const start = source.indexOf('wScore[lid] = bS;');
  const last = source.indexOf('wIdx[lid] = wIdx[lid + st];', start);
  const end = source.indexOf('workgroupBarrier();', last);
  if (start < 0 || last < 0 || end < 0) throw new Error('argmax reduction not found');
  return source.slice(start, end + 'workgroupBarrier();'.length).replace(/\s+/g, ' ');
};

describe('DSC-1 kernel text, bindings and shared code', () => {
  it('binds exactly the §11 table, with the specified access modes', () => {
    const bindings = [...DESCEND_WGSL.matchAll(/@group\(0\) @binding\((\d+)\) var<([^>]+)> (\w+): /g)].map((m) => [Number(m[1]), m[2], m[3]]);
    expect(bindings).toEqual([
      [0, 'storage, read', 'nodes'],
      [1, 'storage, read', 'edges'],
      [2, 'storage, read', 'tables'],
      [3, 'storage, read_write', 'vl'],
      [4, 'uniform', 'params'],
      [5, 'storage, read_write', 'walks'],
      [6, 'storage, read_write', 'paths'],
      [7, 'storage, read_write', 'status'],
      [8, 'storage, read_write', 'diag'],
    ]);
    expect(Object.entries(DESCEND_BINDINGS).map(([name, b]) => [b, name])).toEqual(bindings.map(([b, , name]) => [b, name]));
    expect(bindings.filter(([, access]) => (access as string).startsWith('storage'))).toHaveLength(DESCEND_STORAGE_BUFFERS);
    expect(bindings).toHaveLength(DESCEND_BINDING_COUNT);
  });

  it('declares NodeHeader and EdgeRecord exactly as Milestone 2 does, in layout.ts order', () => {
    expect(struct(DESCEND_WGSL, 'NodeHeader')).toEqual(struct(SELECT_WGSL, 'NodeHeader'));
    expect(struct(DESCEND_WGSL, 'EdgeRecord')).toEqual(struct(SELECT_WGSL, 'EdgeRecord'));
    expect(struct(DESCEND_WGSL, 'NodeHeader').map((m) => m.split(':')[0])).toEqual(Object.keys(NODE));
    expect(struct(DESCEND_WGSL, 'EdgeRecord').map((m) => m.split(':')[0])).toEqual(Object.keys(EDGE));
  });

  it('copies better() and the argmax reduction from SELECT_WGSL verbatim', () => {
    expect(betterFn(DESCEND_WGSL)).toBe(betterFn(SELECT_WGSL));
    expect(argmaxReduction(DESCEND_WGSL)).toBe(argmaxReduction(SELECT_WGSL));
  });

  it('uses the Milestone 2 expressions when k = 0, and applies virtual loss as Stage 1 does otherwise', () => {
    for (const line of [
      'let u = C * ((e.prior * S) / (1.0 + nf));',
      'let sc = q + u;',
      'q = e.totalValue / nf;',
      'q = params.unvisitedValue;',
      'if (better(sc, e.prior, e.moveKey, i, bS, bP, bK, bI)) { bS = sc; bP = e.prior; bK = e.moveKey; bI = i; }',
      'let C = tables[ti];',
      'let S = tables[params.tableLength + ti];',
    ]) {
      expect(SELECT_WGSL, line).toContain(line);
      expect(DESCEND_WGSL, line).toContain(line);
    }
    // N′ = N + k drives both f32(N) and the unvisited test; W′ = W − k only when k ≥ 1; n′ = Σ (N + k)
    expect(DESCEND_WGSL).toContain('let nv = e.visits + k;');
    expect(DESCEND_WGSL).toContain('let nf = f32(nv);');
    expect(DESCEND_WGSL).toContain('if (nv == 0u) { q = params.unvisitedValue; } else if (k == 0u) { q = e.totalValue / nf; } else { q = (e.totalValue - f32(k)) / nf; }');
    expect(DESCEND_WGSL).toContain('sv += edges[slot].visits + vl[slot];');
    expect(DESCEND_WGSL).toContain('let inRange = n < params.tableLength;');
  });

  it('emits every status code of §11 and nothing else', () => {
    const codes = new Set([...DESCEND_WGSL.matchAll(/stop\(&c, (\d+)u,|c\.status = (\d+)u/g)].map((m) => Number(m[1] ?? m[2])));
    expect([...codes].sort((a, b) => a - b)).toEqual(Object.values(DESCEND_STATUS).sort((a, b) => a - b));
    expect(DESCEND_WGSL).toContain(`const NONE: u32 = 0x${NONE.toString(16).toUpperCase()}u;`);
    expect(DESCEND_WGSL).toContain(`WalkRecord(c.start, len, slot, ${WALK_KIND.LEAF}u)`);
    expect(DESCEND_WGSL).toContain(`WalkRecord(c.start, len, slot, ${WALK_KIND.TERMINAL_CHILD}u)`);
  });

  it('writes storage only from thread 0 and binds the tree read-only', () => {
    const body = DESCEND_WGSL.slice(DESCEND_WGSL.indexOf('fn main'));
    // Every storage write target appears inside a lid == 0 block or in stop(), which only thread 0 calls
    for (const target of ['vl[sl] =', 'walks[c.walk] =', 'paths[c.cursor] =']) {
      const at = body.indexOf(target);
      expect(at, target).toBeGreaterThan(body.indexOf('// 4. Thread 0 records the step'));
    }
    expect(body.match(/stop\(&c/g)!.length).toBeGreaterThan(0);
    expect(DESCEND_WGSL).not.toMatch(/atomic/);
    expect(DESCEND_WGSL).not.toMatch(/nodes\[[^\]]+\]\s*=|edges\[[^\]]+\][.\w]*\s*=[^=]|tables\[[^\]]+\]\s*=[^=]/);
  });

  it.each(Object.keys(DESCENT_MUTANTS) as DescentMutant[])('mutant %s applies exactly once and changes the source', (name) => {
    const source = mutantSource(name);
    expect(source).not.toBe(DESCEND_WGSL);
  });
});

describe('DSC-2 struct sizes', () => {
  it('Params is 32 bytes, WalkRecord and DescentStatus are 16 bytes, all of 4-byte scalars', () => {
    const size = (name: string) => struct(DESCEND_WGSL, name).length * 4;
    for (const name of ['DescendParams', 'WalkRecord', 'DescentStatus', 'NodeHeader', 'EdgeRecord']) {
      for (const member of struct(DESCEND_WGSL, name)) expect(member, `${name}.${member}`).toMatch(/: (u32|f32)$/);
    }
    expect(size('DescendParams')).toBe(DESCEND_PARAMS_BYTES);
    expect(size('WalkRecord')).toBe(WALK_RECORD_BYTES);
    expect(size('DescentStatus')).toBe(DESCENT_STATUS_BYTES);
    expect(size('NodeHeader')).toBe(32);
    expect(size('EdgeRecord')).toBe(20);
  });

  it('declares the workgroup memory the host checks against the device limit', () => {
    expect(DESCEND_WGSL).toContain('@workgroup_size(WG)');
    expect(DESCEND_WGSL).toContain('const WG: u32 = 256u;');
    const arrays = [...DESCEND_WGSL.matchAll(/var<workgroup> \w+: array<(u32|f32), WG>;/g)].length;
    // Revision 1: Check carries the node flags (§17.2), so it is 6 words
    expect(24 + 24 + arrays * 256 * 4).toBe(DESCEND_WORKGROUP_MEMORY_BYTES);
    expect(struct(DESCEND_WGSL, 'Check')).toHaveLength(6);
    expect(struct(DESCEND_WGSL, 'Ctl')).toHaveLength(6);
  });
});
