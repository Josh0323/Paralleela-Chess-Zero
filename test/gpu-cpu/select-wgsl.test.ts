/**
 * Static validation of the WGSL selection kernel (docs/MILESTONE2_GPU_SELECTION_SPEC.md §3–§5)
 *
 * These tests read the shader source only. They check layouts, bindings, access modes, the absence of mutation and atomics,
 * the CPU-semantics expressions, and agreement with the specification text
 * They do not compile or execute the shader, so they make no claim of CPU/GPU parity; that is P4
 */

import { describe, expect, it } from 'vitest';

import { EDGE, EDGE_RECORD_BYTES, NODE, NODE_HEADER_BYTES } from '../../src/gpu/layout.js';
import {
  DIAG_VALUES_PER_EDGE,
  PARAMS_BYTES,
  SELECT_BINDINGS,
  SELECT_DIAG_OVERRIDE,
  SELECT_ENTRY_POINT,
  SELECT_RESULT_BYTES,
  SELECT_STATUS,
  SELECT_WGSL,
  SELECT_WORKGROUP_MEMORY_BYTES,
  SELECT_WORKGROUP_SIZE,
} from '../../src/gpu/select.wgsl.js';

interface FileSystem {
  readFileSync(path: URL, encoding: 'utf8'): string;
}
const { readFileSync } = (await import('node:' + 'fs')) as FileSystem;
const SPEC = readFileSync(new URL('../../docs/MILESTONE2_GPU_SELECTION_SPEC.md', import.meta.url), 'utf8');

/** WGSL without // comments */
const CODE = SELECT_WGSL.replace(/\/\/[^\n]*/g, '');

interface Member {
  readonly name: string;
  readonly type: string;
}

function structs(source: string): Map<string, Member[]> {
  const out = new Map<string, Member[]>();
  const text = source.replace(/\/\/[^\n]*/g, '');
  for (const match of text.matchAll(/struct\s+(\w+)\s*\{([^}]*)\}/g)) {
    const members = match[2]!
      .split(/[,\n]/)
      .map((part) => part.trim())
      .filter((part) => part.length > 0)
      .map((part) => {
        const [name, type] = part.split(':').map((s) => s.trim());
        return { name: name!, type: type! };
      });
    out.set(match[1]!, members);
  }
  return out;
}

const SIZE: Readonly<Record<string, number>> = { u32: 4, f32: 4 };

/** Byte offsets of the members of a struct of 4-byte scalars, and its size */
function layoutOf(members: readonly Member[]): { offsets: Record<string, number>; size: number } {
  const offsets: Record<string, number> = {};
  let offset = 0;
  for (const { name, type } of members) {
    expect(SIZE[type], `${name}: ${type} must be a 4-byte scalar`).toBe(4);
    offsets[name] = offset;
    offset += 4;
  }
  return { offsets, size: offset };
}

const KERNEL_STRUCTS = structs(SELECT_WGSL);

describe('struct layouts match src/gpu/layout.ts and the specification', () => {
  it('NodeHeader is 8 u32 words at the word offsets of NODE, 32 bytes', () => {
    const members = KERNEL_STRUCTS.get('NodeHeader')!;
    expect(members.every((m) => m.type === 'u32')).toBe(true);
    const { offsets, size } = layoutOf(members);
    expect(size).toBe(NODE_HEADER_BYTES);
    expect(Object.fromEntries(Object.entries(offsets).map(([k, v]) => [k, v / 4]))).toEqual(NODE);
  });

  it('EdgeRecord has prior and totalValue as f32 and the rest as u32, at the byte offsets of EDGE, 20 bytes', () => {
    const members = KERNEL_STRUCTS.get('EdgeRecord')!;
    expect(members).toEqual([
      { name: 'prior', type: 'f32' },
      { name: 'totalValue', type: 'f32' },
      { name: 'visits', type: 'u32' },
      { name: 'child', type: 'u32' },
      { name: 'moveKey', type: 'u32' },
    ]);
    const { offsets, size } = layoutOf(members);
    expect(size).toBe(EDGE_RECORD_BYTES);
    expect(offsets).toEqual(EDGE);
  });

  it('Params and SelectResult are 32 bytes each, with unvisitedValue the only f32', () => {
    const params = KERNEL_STRUCTS.get('Params')!;
    expect(layoutOf(params).size).toBe(PARAMS_BYTES);
    expect(params.filter((m) => m.type === 'f32').map((m) => m.name)).toEqual(['unvisitedValue']);
    const result = KERNEL_STRUCTS.get('SelectResult')!;
    expect(layoutOf(result).size).toBe(SELECT_RESULT_BYTES);
    expect(result.map((m) => m.name)).toEqual(['status', 'localIndex', 'edgeSlot', 'child', 'parentVisits', 'moveKey', '_pad0', '_pad1']);
  });

  it('declares the same members, in the same order, as the structs in §3.1 of the specification', () => {
    const specBlock = /```wgsl\n(struct NodeHeader[\s\S]*?)```/.exec(SPEC)![1]!;
    const specStructs = structs(specBlock);
    for (const name of ['NodeHeader', 'EdgeRecord', 'Params', 'SelectResult']) {
      expect(KERNEL_STRUCTS.get(name), name).toEqual(specStructs.get(name));
    }
  });
});

describe('bindings match §3.2', () => {
  const bindings = [...CODE.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var<([^>]+)>\s*(\w+)\s*:\s*([^;]+);/g)].map((m) => ({
    group: Number(m[1]),
    binding: Number(m[2]),
    space: m[3]!.replace(/\s+/g, ''),
    name: m[4]!,
    type: m[5]!.trim(),
  }));

  it('declares exactly the seven bindings of group 0, with the specified access modes and types', () => {
    expect(bindings).toEqual([
      { group: 0, binding: 0, space: 'storage,read', name: 'nodes', type: 'array<NodeHeader>' },
      { group: 0, binding: 1, space: 'storage,read', name: 'edges', type: 'array<EdgeRecord>' },
      { group: 0, binding: 2, space: 'storage,read', name: 'tables', type: 'array<f32>' },
      { group: 0, binding: 3, space: 'storage,read', name: 'requests', type: 'array<u32>' },
      { group: 0, binding: 4, space: 'uniform', name: 'params', type: 'Params' },
      { group: 0, binding: 5, space: 'storage,read_write', name: 'diag', type: 'array<f32>' },
      { group: 0, binding: 6, space: 'storage,read_write', name: 'results', type: 'array<SelectResult>' },
    ]);
    expect(Object.fromEntries(bindings.map((b) => [b.name, b.binding]))).toEqual(SELECT_BINDINGS);
  });

  it('uses 6 storage buffers and 1 uniform buffer, within the default limit of 8 storage buffers per stage', () => {
    const storage = bindings.filter((b) => b.space.startsWith('storage')).length;
    expect(storage).toBe(6);
    expect(storage).toBeLessThanOrEqual(8);
    expect(bindings.filter((b) => b.space === 'uniform')).toHaveLength(1);
  });

  it('agrees with the binding table of §3.2 in the specification', () => {
    const rows = [...SPEC.matchAll(/^\| (\d) \| `(\w+)` \| `([^`]+)` \|/gm)].map((m) => ({ binding: Number(m[1]), name: m[2]!, space: m[3]!.replace(/\s+/g, '') }));
    expect(rows).toEqual(bindings.map(({ binding, name, space }) => ({ binding, name, space })));
  });
});

describe('the kernel never mutates the tree', () => {
  it('assigns to no snapshot or input binding, and takes no pointer to one', () => {
    for (const name of ['nodes', 'edges', 'tables', 'requests', 'params']) {
      expect(new RegExp(`\\b${name}\\s*(\\[[^\\]]*\\])?(\\.\\w+)*\\s*(=(?!=)|\\+=|-=|\\*=|/=|\\+\\+|--)`).test(CODE), name).toBe(false);
      expect(new RegExp(`&\\s*${name}\\b`).test(CODE), `&${name}`).toBe(false);
    }
  });

  it('writes only results[r] and, under DIAG, diag', () => {
    const writes = [...CODE.matchAll(/\b(results|diag)\s*\[([^\]]*)\]\s*=(?!=)/g)].map((m) => `${m[1]}[${m[2]!.trim()}]`);
    expect(new Set(writes.map((w) => w.split('[')[0]))).toEqual(new Set(['results', 'diag']));
    expect(writes.filter((w) => w.startsWith('results'))).toEqual(['results[r]', 'results[r]']);
    expect(CODE).toMatch(/if \(DIAG\) \{ let d = \(r \* params\.diagStride \+ i\) \* 3u; diag\[d\] = q; diag\[d \+ 1u\] = u; diag\[d \+ 2u\] = sc; \}/);
    expect(DIAG_VALUES_PER_EDGE).toBe(3);
  });

  it('uses no atomics, no storage barriers, no textures, and no optional language features', () => {
    for (const forbidden of [/atomic/, /storageBarrier/, /texture/, /^\s*enable\b/m, /var<private>/]) {
      expect(forbidden.test(CODE), String(forbidden)).toBe(false);
    }
  });
});

describe('dispatch shape', () => {
  it('has one compute entry point with workgroup size 256 and the DIAG override defaulting to false', () => {
    expect([...CODE.matchAll(/@compute/g)]).toHaveLength(1);
    expect(CODE).toMatch(new RegExp(`@compute @workgroup_size\\(WG\\)\\s*fn ${SELECT_ENTRY_POINT}\\(`));
    expect(CODE).toMatch(/const WG: u32 = 256u;/);
    expect(SELECT_WORKGROUP_SIZE).toBe(256);
    expect(CODE).toMatch(new RegExp(`override ${SELECT_DIAG_OVERRIDE}: bool = false;`));
  });

  it('uses 5136 bytes of workgroup memory, within the default 16384', () => {
    const decls = [...CODE.matchAll(/var<workgroup>\s+\w+\s*:\s*([^;]+);/g)].map((m) => m[1]!.trim());
    const bytes = decls.reduce((sum, type) => sum + (type === 'Check' ? 16 : /^array<(u32|f32), WG>$/.test(type) ? 4 * 256 : Number.NaN), 0);
    expect(bytes).toBe(SELECT_WORKGROUP_MEMORY_BYTES);
    expect(bytes).toBe(5136);
    expect(bytes).toBeLessThanOrEqual(16384);
  });

  it('derives the request index from a 2D grid and returns uniformly for padding workgroups', () => {
    expect(CODE).toMatch(/let r = wg\.y \* params\.gridWidth \+ wg\.x;/);
    expect(CODE).toMatch(/if \(r >= params\.requestCount\) \{ return; \}/);
    expect(CODE).toMatch(/let chk = workgroupUniformLoad\(&wCheck\);/);
  });
});

describe('CPU PUCT semantics are expressed as specified', () => {
  it('sums completed visits for n and indexes both tables by n itself, never n + 1', () => {
    expect(CODE).toMatch(/s \+= edges\[chk\.edgeStart \+ i\]\.visits;/);
    expect(CODE).toMatch(/let ti = min\(n, params\.tableLength - 1u\);/);
    expect(CODE).toMatch(/let C = tables\[ti\];/);
    expect(CODE).toMatch(/let S = tables\[params\.tableLength \+ ti\];/);
    expect(/\bn \+ 1u\b|\b1u \+ n\b/.test(CODE)).toBe(false);
  });

  it('uses unvisitedValue exactly when N = 0, and W / N otherwise', () => {
    expect(CODE).toMatch(/if \(e\.visits == 0u\) \{ q = params\.unvisitedValue; \} else \{ q = e\.totalValue \/ nf; \}/);
  });

  it('computes u = C · ((P · S) / (1 + N)) with Stage 1 grouping, and score = q + u', () => {
    expect(CODE).toMatch(/let u = C \* \(\(e\.prior \* S\) \/ \(1\.0 \+ nf\)\);/);
    expect(CODE).toMatch(/let sc = q \+ u;/);
  });

  it('computes no transcendental function on the GPU; C and √n come only from the tables', () => {
    expect(/\b(sqrt|inverseSqrt|log|log2|exp|exp2|pow)\s*\(/.test(CODE)).toBe(false);
  });

  it('breaks ties by score, then prior, then key, with NONE lowest, in both the per-thread loop and the reduction', () => {
    const better = /fn better\([^)]*\) -> bool \{([\s\S]*?)\n\}/.exec(CODE)![1]!;
    const lines = better.split('\n').map((l) => l.trim()).filter(Boolean);
    expect(lines).toEqual([
      'if (ib == NONE) { return ia != NONE; }',
      'if (ia == NONE) { return false; }',
      'if (sa != sb) { return sa > sb; }',
      'if (pa != pb) { return pa > pb; }',
      'return ka < kb;',
    ]);
    expect([...CODE.matchAll(/\bbetter\(/g)]).toHaveLength(3);
  });

  it('reports each status code of §4 with the values exported by SELECT_STATUS', () => {
    expect(SELECT_STATUS).toEqual({ OK: 0, INVALID_NODE: 1, TERMINAL_NODE: 2, EMPTY_NODE: 3, VISIT_SUM_MISMATCH: 4, TABLE_RANGE: 5 });
    expect(CODE).toMatch(/if \(ni >= params\.nodeCount\) \{ c\.status = 1u; \}/);
    expect(CODE).toMatch(/if \(h\.kind == 1u\) \{ c\.status = 2u; \} else if \(h\.edgeCount == 0u\) \{ c\.status = 3u; \}/);
    expect(CODE).toMatch(/if \(n != chk\.visitSum\) \{ status = 4u; \} else if \(!inRange\) \{ status = 5u; \}/);
  });
});

describe('agreement with the normative kernel in §5 of the specification', () => {
  it('contains the §5 kernel text verbatim, up to whitespace', () => {
    const block = /```wgsl\n(const WG: u32 = 256u;[\s\S]*?)```/.exec(SPEC)![1]!;
    const normalize = (text: string) => text.replace(/\s+/g, ' ').trim();
    const kernel = SELECT_WGSL.slice(SELECT_WGSL.indexOf('const WG: u32'));
    expect(normalize(kernel)).toBe(normalize(block));
  });
});
