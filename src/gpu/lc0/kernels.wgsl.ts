/**
 * WGSL kernels of the hand-written lc0 attention-body network, in float32 or float16
 *
 * Activations are row-major [rows × channels] with one row per square, so a batch of B positions has B · 64 rows
 * Every kernel reads its sizes from a 16-byte uniform at binding 0, so one pipeline serves every batch size
 * Kernels that cover more than 65535 workgroups take a 2D grid and linearize it with num_workgroups (see gridFor)
 *
 * Precision: weights and activations are stored as `storage` (S in the WGSL), and matmul and attention dot products
 * accumulate in `accumulate` (Acc). Whatever the precision, these are always computed in f32: activation functions (Mish's
 * exponential overflows f16 beyond x ≈ 11), LayerNorm statistics, softmax, split-K partial sums, and the network outputs
 */

export type Activation = 'none' | 'mish' | 'swish' | 'sqrrelu' | 'relu';

/**
 * What happens after bias and activation:
 * - 'residual': y = alpha · y + R[row, col], the scaled skip connection of the encoders
 * - 'gate': y = y · G[row mod 64, col] + H[row mod 64, col], the input embedding's per-square gating
 */
export type Epilogue = 'none' | 'residual' | 'gate';

export interface MatmulVariant {
  readonly activation: Activation;
  readonly epilogue: Epilogue;
  readonly bias: boolean;
}

export type FloatType = 'f32' | 'f16';

export interface Precision {
  /** Type of weights and activations in GPU memory */
  readonly storage: FloatType;
  /**
   * Type of matmul and attention dot-product accumulators; 'mixed' accumulates in f16 within one K tile of a matmul and
   * adds each tile's sum into f32, which bounds f16 summation to tileK terms (attention dots, 32 terms, stay f16)
   */
  readonly accumulate: FloatType | 'mixed';
}

export const F32: Precision = Object.freeze({ storage: 'f32', accumulate: 'f32' });
/** f16 storage and f16 matmul arithmetic, as lc0's Metal backend runs by default */
export const F16: Precision = Object.freeze({ storage: 'f16', accumulate: 'f16' });
/** f16 storage and arithmetic, with f32 sums across matmul K tiles */
export const F16_MIXED: Precision = Object.freeze({ storage: 'f16', accumulate: 'mixed' });
/** f16 storage with f32 accumulation: half the memory traffic, with less rounding error */
export const F16_F32_ACCUMULATE: Precision = Object.freeze({ storage: 'f16', accumulate: 'f32' });

/** Bytes per stored value */
export function storageBytes(precision: Precision): number {
  return precision.storage === 'f16' ? 2 : 4;
}

/**
 * The shape of a matmul workgroup: a tileM × tileN output tile, with each thread computing a threadM × threadN block,
 * so a workgroup has (tileM / threadM) × (tileN / threadN) threads; tileK is the K depth staged in workgroup memory per step
 * Every size is a multiple of 4, since rows of A and W move as vec4
 */
export interface MatmulTiling {
  readonly tileM: number;
  readonly tileN: number;
  readonly threadM: number;
  readonly threadN: number;
  readonly tileK: number;
}

export const DEFAULT_TILING: MatmulTiling = { tileM: 64, tileN: 64, threadM: 4, threadN: 4, tileK: 16 };

/** Workgroup size of the one-dimensional kernels, and threads per row of the LayerNorm kernel */
export const LINEAR_WORKGROUP = 256;
export const LAYER_NORM_WORKGROUP = 64;

const ACTIVATIONS: Record<Activation, string> = {
  none: 'return x;',
  // x · tanh(softplus(x)) = x · n / (n + 2) with n = e^x (e^x + 2); exact, and free of tanh's overflow for large x
  mish: 'let e = exp(min(x, vec4f(20.0))); let n = e * (e + 2.0); return select(x * n / (n + 2.0), x, x > vec4f(20.0));',
  swish: 'return x / (1.0 + exp(-x));',
  sqrrelu: 'let r = max(x, vec4f(0.0)); return r * r;',
  relu: 'return max(x, vec4f(0.0));',
};

/** The linear index of this invocation in a gridFor grid of LINEAR_WORKGROUP-thread workgroups */
const LINEAR_INDEX = `fn linearIndex(wg: vec3u, nwg: vec3u, lid: vec3u) -> u32 {
  return (wg.y * nwg.x + wg.x) * ${LINEAR_WORKGROUP}u + lid.x;
}`;

/** The type aliases every kernel uses: S and S4 for storage, Acc and Acc4 for accumulation */
function header(precision: Precision): string {
  const acc = precision.accumulate === 'f32' ? 'f32' : 'f16';
  const f16 = precision.storage === 'f16' || acc === 'f16';
  return `${f16 ? 'enable f16;\n' : ''}alias S = ${precision.storage};
alias S4 = vec4<${precision.storage}>;
alias Acc = ${acc};
alias Acc4 = vec4<${acc}>;`;
}

/**
 * Bindings and the finish() function that apply bias, activation and epilogue (in f32) to the vec4 at row r, column group c4
 * Shared by the matmul and the split-K reduction; both read alpha from p.extra
 */
function epilogueWgsl(variant: MatmulVariant): string {
  const extra =
    variant.epilogue === 'residual'
      ? '@group(0) @binding(5) var<storage, read> R: array<S4>;'
      : variant.epilogue === 'gate'
        ? '@group(0) @binding(5) var<storage, read> G: array<S4>;\n@group(0) @binding(6) var<storage, read> H: array<S4>;'
        : '';
  const tail =
    variant.epilogue === 'residual'
      ? 'v = v * bitcast<f32>(p.extra) + vec4f(R[r * n4 + c4]);'
      : variant.epilogue === 'gate'
        ? 'let g = (r % 64u) * n4 + c4; v = v * vec4f(G[g]) + vec4f(H[g]);'
        : '';
  return `${variant.bias ? '@group(0) @binding(3) var<storage, read> bias: array<S4>;' : ''}
@group(0) @binding(4) var<storage, read_write> C: array<S4>;
${extra}

fn activate(x: vec4f) -> vec4f { ${ACTIVATIONS[variant.activation]} }

fn finish(r: u32, c4: u32, n4: u32, acc: vec4f) {
  var v = activate(acc${variant.bias ? ' + vec4f(bias[c4])' : ''});
  ${tail}
  C[r * n4 + c4] = S4(v);
}`;
}

/**
 * C[M × N] = epilogue(activation(A[M × K] · W[K × N] + bias))
 *
 * With split (split-K), workgroup z multiplies only K range [z · kChunk, (z + 1) · kChunk) and writes its raw partial product
 * in f32 to C[z] (a partials buffer); matmulReduceWgsl then sums the partials and applies bias, activation and epilogue
 * This gives small-batch matmuls with a long K (smolgen dense1: M = batch, K = 2048) enough workgroups to fill the GPU
 *
 * K and N must be multiples of 4. Bindings: 0 params {M, N, K, extra}, 1 A, 2 W, 3 bias (when present), 4 C, 5 R or G, 6 H
 * extra is alpha (as f32 bits) without split and kChunk with split; a split kernel has no bias or epilogue bindings
 */
export function matmulWgsl(variant: MatmulVariant, tiling: MatmulTiling = DEFAULT_TILING, split = false, precision: Precision = F32): string {
  const { tileM, tileN, threadM, threadN, tileK } = tiling;
  const tx = tileN / threadN;
  const ty = tileM / threadM;
  const threads = tx * ty;
  const aUnits = (tileM * tileK) / 16;
  const aLoads = Math.ceil(aUnits / threads);
  const wLoads = (tileN * tileK) / 4 / threads;
  if (![tileM, tileN, threadM, threadN, tileK].every((x) => x % 4 === 0) || !Number.isInteger(wLoads)) {
    throw new Error(`Unsupported matmul tiling ${JSON.stringify(tiling)}`);
  }
  const rn4 = threadN / 4;
  // The accumulators are named registers and the inner loops are unrolled here: indexing an accumulator array with loop
  // variables made the Metal compiler keep it in memory, which made larger thread blocks up to 8× slower
  const rows = Array.from({ length: threadM }, (_, i) => i);
  const cols = Array.from({ length: rn4 }, (_, j) => j);
  const mixed = precision.accumulate === 'mixed';
  // With mixed accumulation, acc* are f32 totals and tile* the f16 sums of the current K tile
  const sum = mixed ? 'tile' : 'acc';
  const declare = rows.flatMap((i) => cols.map((j) => `  var acc${i}_${j} = ${mixed ? 'vec4f' : 'Acc4'}(0.0);`)).join('\n');
  const tileStart = mixed ? rows.flatMap((i) => cols.map((j) => `    var tile${i}_${j} = Acc4(0.0);`)).join('\n') : '';
  const tileEnd = mixed ? rows.flatMap((i) => cols.map((j) => `    acc${i}_${j} += vec4f(tile${i}_${j});`)).join('\n') : '';
  const inner = [
    ...cols.map((j) => `      let w${j} = Acc4(Ws[k * TN4 + lid.x * ${rn4}u + ${j}u]);`),
    ...Array.from({ length: threadM / 4 }, (_, i4) => [
      `      let a${i4} = Acc4(As[k * TM4 + lid.y * ${threadM / 4}u + ${i4}u]);`,
      ...[0, 1, 2, 3].flatMap((c) => cols.map((j) => `      ${sum}${i4 * 4 + c}_${j} += a${i4}.${'xyzw'[c]} * w${j};`)),
    ]).flat(),
  ].join('\n');
  const store = rows
    .flatMap((i) =>
      cols.map((j) => {
        const write = split ? `C[(wg.z * p.M + r) * n4 + c4] = vec4f(acc${i}_${j});` : `finish(r, c4, n4, vec4f(acc${i}_${j}));`;
        return `  { let r = row0 + lid.y * ${threadM}u + ${i}u; let c4 = col4 + lid.x * ${rn4}u + ${j}u; if (r < p.M && c4 < n4) { ${write} } }`;
      }),
    )
    .join('\n');
  return /* wgsl */ `
${header(precision)}
struct Params { M: u32, N: u32, K: u32, extra: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> A: array<S4>;
@group(0) @binding(2) var<storage, read> W: array<S4>;
${split ? '@group(0) @binding(4) var<storage, read_write> C: array<vec4f>;' : epilogueWgsl(variant)}

const TM4 = ${tileM / 4}u;
const TN4 = ${tileN / 4}u;
const TK = ${tileK}u;

// As[k][m / 4] and Ws[k][n / 4]: each thread reads its rows and its columns as whole vec4s
var<workgroup> As: array<S4, ${(tileK * tileM) / 4}>;
var<workgroup> Ws: array<S4, ${(tileK * tileN) / 4}>;

@compute @workgroup_size(${tx}, ${ty})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row0 = wg.y * ${tileM}u;
  let col4 = wg.x * TN4;
  let t = lid.y * ${tx}u + lid.x;
  let k4 = p.K / 4u;
  let n4 = p.N / 4u;
  ${split ? 'let kBegin = wg.z * p.extra;\n  let kEnd = min(p.K, kBegin + p.extra);' : 'let kBegin = 0u;\n  let kEnd = p.K;'}
${declare}
  for (var k0 = kBegin; k0 < kEnd; k0 += TK) {
    for (var i = 0u; i < ${aLoads}u; i++) {
      // A tile: each unit is 4 rows × 4 k values, read as four vec4s along k and written to As transposed as four whole vec4s
      // (writing single components of a shared vec4 from different threads would race: stores are read-modify-write)
      let e = t + i * ${threads}u;
      if (e < ${aUnits}u) {
        let m4 = e / (TK / 4u);
        let kq = e % (TK / 4u);
        let row = row0 + m4 * 4u;
        let col = k0 / 4u + kq;
        let inK = k0 + kq * 4u < kEnd;
        var v0 = S4(0.0);
        var v1 = S4(0.0);
        var v2 = S4(0.0);
        var v3 = S4(0.0);
        if (inK && row < p.M) { v0 = A[row * k4 + col]; }
        if (inK && row + 1u < p.M) { v1 = A[(row + 1u) * k4 + col]; }
        if (inK && row + 2u < p.M) { v2 = A[(row + 2u) * k4 + col]; }
        if (inK && row + 3u < p.M) { v3 = A[(row + 3u) * k4 + col]; }
        let s = kq * 4u * TM4 + m4;
        As[s] = S4(v0.x, v1.x, v2.x, v3.x);
        As[s + TM4] = S4(v0.y, v1.y, v2.y, v3.y);
        As[s + 2u * TM4] = S4(v0.z, v1.z, v2.z, v3.z);
        As[s + 3u * TM4] = S4(v0.w, v1.w, v2.w, v3.w);
      }
    }
    for (var i = 0u; i < ${wLoads}u; i++) {
      let e = t + i * ${threads}u;
      let k = e / TN4;
      let nq = e % TN4;
      var v = S4(0.0);
      if (k0 + k < kEnd && col4 + nq < n4) { v = W[(k0 + k) * n4 + col4 + nq]; }
      Ws[k * TN4 + nq] = v;
    }
    workgroupBarrier();
${tileStart}
    for (var k = 0u; k < TK; k++) {
${inner}
    }
${tileEnd}
    workgroupBarrier();
  }
${store}
}
`;
}

/**
 * Sums f32 split-K partials [splits × M × N] and applies bias, activation and epilogue, one thread per output vec4
 *
 * Bindings: 0 params {M, N, splits, extra = alpha}, 1 partials, 3 bias (when present), 4 C, 5 R or G, 6 H
 */
export function matmulReduceWgsl(variant: MatmulVariant, precision: Precision = F32): string {
  return /* wgsl */ `
${header(precision)}
struct Params { M: u32, N: u32, splits: u32, extra: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> partials: array<vec4f>;
${epilogueWgsl(variant)}

${LINEAR_INDEX}

@compute @workgroup_size(${LINEAR_WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let idx = linearIndex(wg, nwg, lid);
  let n4 = p.N / 4u;
  let total = p.M * n4;
  if (idx >= total) { return; }
  var acc = vec4f(0.0);
  for (var z = 0u; z < p.splits; z++) { acc += partials[z * total + idx]; }
  finish(idx / n4, idx % n4, n4, acc);
}
`;
}

/**
 * In-place LayerNorm over each row of X, one workgroup per row: X = (X − mean) / sqrt(var + eps) · gamma + beta, computed in f32
 *
 * Bindings: 0 params {rows, C, eps}, 1 X, 2 gamma, 3 beta
 */
export function layerNormWgsl(precision: Precision = F32): string {
  return /* wgsl */ `
${header(precision)}
struct Params { rows: u32, C: u32, eps: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> X: array<S>;
@group(0) @binding(2) var<storage, read> gamma: array<S>;
@group(0) @binding(3) var<storage, read> beta: array<S>;

const WG = ${LAYER_NORM_WORKGROUP}u;
var<workgroup> red: array<f32, WG>;

fn reduce(lane: u32, value: f32) -> f32 {
  red[lane] = value;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lane < s) { red[lane] += red[lane + s]; }
    workgroupBarrier();
  }
  let total = red[0];
  workgroupBarrier();
  return total;
}

@compute @workgroup_size(${LAYER_NORM_WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row = wg.y * nwg.x + wg.x;
  if (row >= p.rows) { return; }
  let base = row * p.C;
  var s = 0.0;
  for (var i = lid.x; i < p.C; i += WG) { s += f32(X[base + i]); }
  let mean = reduce(lid.x, s) / f32(p.C);
  var q = 0.0;
  for (var i = lid.x; i < p.C; i += WG) { let d = f32(X[base + i]) - mean; q += d * d; }
  let inv = inverseSqrt(reduce(lid.x, q) / f32(p.C) + p.eps);
  for (var i = lid.x; i < p.C; i += WG) { X[base + i] = S((f32(X[base + i]) - mean) * inv * f32(gamma[i]) + f32(beta[i])); }
}
`;
}

/**
 * Builds the embedding input: row b · 64 + s is square s's 112 input planes followed by its position encoding
 *
 * Bindings: 0 params {rows}, 1 planes [B × 112 × 64] (always f32), 2 position [64 × positionChannels], 3 out [B · 64 × (112 + positionChannels)]
 */
export function embedInputWgsl(planes: number, positionChannels: number, precision: Precision = F32): string {
  const width = planes + positionChannels;
  return /* wgsl */ `
${header(precision)}
struct Params { rows: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> planes: array<f32>;
@group(0) @binding(2) var<storage, read> position: array<S>;
@group(0) @binding(3) var<storage, read_write> out: array<S>;

${LINEAR_INDEX}

@compute @workgroup_size(${LINEAR_WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let idx = linearIndex(wg, nwg, lid);
  if (idx >= p.rows * ${width}u) { return; }
  let r = idx / ${width}u;
  let c = idx % ${width}u;
  let b = r / 64u;
  let s = r % 64u;
  if (c < ${planes}u) {
    out[idx] = S(planes[(b * ${planes}u + c) * 64u + s]);
  } else {
    out[idx] = position[s * ${positionChannels}u + c - ${planes}u];
  }
}
`;
}

/**
 * Multi-head self-attention with the smolgen logit bias, one workgroup per (head, position) and one thread per query square
 *
 * S = softmax(Q_h K_hᵀ · scale + smolgen[b, h]); out[:, h · D .. (h + 1) · D] = S · V_h
 * K and V of the head are staged in workgroup memory: 2 · 64 · D values, 16 KiB at D = 32 in f32
 * The softmax is online (running max and sum, rescaling the accumulator when the max grows), so no thread keeps a row of
 * 64 scores in a dynamically indexed array, which the compiler would spill to memory
 *
 * Bindings: 0 params {batch, scale}, 1 qkv [B · 64 × 3E] (columns Q | K | V), 2 smolgen [B × heads × 64 × 64], 3 out [B · 64 × E]
 */
export function attentionWgsl(embedding: number, heads: number, precision: Precision = F32): string {
  const depth = embedding / heads;
  if (depth % 4 !== 0 || embedding % 4 !== 0) throw new Error(`Unsupported attention shape: ${embedding} channels in ${heads} heads`);
  const d4 = depth / 4;
  return /* wgsl */ `
${header(precision)}
struct Params { batch: u32, scale: f32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<S4>;
@group(0) @binding(2) var<storage, read> smolgen: array<S4>;
@group(0) @binding(3) var<storage, read_write> out: array<S4>;

const D4 = ${d4}u;
const E4 = ${embedding / 4}u;
const HEADS = ${heads}u;

var<workgroup> Ks: array<S4, ${64 * d4}>;
var<workgroup> Vs: array<S4, ${64 * d4}>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let h = wg.x;
  let b = wg.y;
  let q = lid.x;
  for (var i = lid.x; i < 64u * D4; i += 64u) {
    let base = (b * 64u + i / D4) * 3u * E4 + h * D4 + i % D4;
    Ks[i] = qkv[base + E4];
    Vs[i] = qkv[base + 2u * E4];
  }
  workgroupBarrier();

  var qv: array<Acc4, D4>;
  let qBase = (b * 64u + q) * 3u * E4 + h * D4;
  for (var d = 0u; d < D4; d++) { qv[d] = Acc4(vec4f(qkv[qBase + d]) * p.scale); }

  var acc: array<vec4f, D4>;
  var m = -3.402823e38;
  var l = 0.0;
  let biasBase = ((b * HEADS + h) * 64u + q) * 16u;
  for (var k4 = 0u; k4 < 16u; k4++) {
    let bias = vec4f(smolgen[biasBase + k4]);
    for (var j = 0u; j < 4u; j++) {
      let k = k4 * 4u + j;
      var dv = Acc4(0.0);
      for (var d = 0u; d < D4; d++) { dv += qv[d] * Acc4(Ks[k * D4 + d]); }
      let x = f32(dv.x + dv.y + dv.z + dv.w) + bias[j];
      if (x > m) {
        let c = exp(m - x);
        l *= c;
        for (var d = 0u; d < D4; d++) { acc[d] *= c; }
        m = x;
      }
      let e = exp(x - m);
      l += e;
      for (var d = 0u; d < D4; d++) { acc[d] += e * vec4f(Vs[k * D4 + d]); }
    }
  }
  let inv = 1.0 / l;
  let outBase = (b * 64u + q) * E4 + h * D4;
  for (var d = 0u; d < D4; d++) { out[outBase + d] = S4(acc[d] * inv); }
}
`;
}

/**
 * The 1858 policy logits in f32, computed directly at the gathered indices rather than as the full 64 × 64 + 192 matrix
 *
 * Raw index i < 4096 is from-square i / 64 to to-square i mod 64: (Q_from · K_to) · scale
 * Raw index 4096 + f · 24 + t · 3 + piece is a promotion from file f of rank 7 to file t of rank 8:
 *   (Q_{48 + f} · K_{56 + t}) · scale + K_{56 + t} · (P[:, piece] + P[:, 3]), with P the depth × 4 promotion matrix
 *
 * Bindings: 0 params {batch, scale}, 1 qk [B · 64 × 2 · depth] (columns Q | K), 2 promotion [depth × 4], 3 mapping [1858], 4 out (f32)
 */
export function policyWgsl(depth: number, outputs: number, precision: Precision = F32): string {
  return /* wgsl */ `
${header(precision)}
struct Params { batch: u32, scale: f32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qk: array<S>;
@group(0) @binding(2) var<storage, read> promotion: array<S>;
@group(0) @binding(3) var<storage, read> mapping: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

const DEPTH = ${depth}u;
const OUTPUTS = ${outputs}u;

${LINEAR_INDEX}

fn dotQK(b: u32, src: u32, dst: u32) -> f32 {
  let q = (b * 64u + src) * 2u * DEPTH;
  let k = (b * 64u + dst) * 2u * DEPTH + DEPTH;
  var acc = 0.0;
  for (var c = 0u; c < DEPTH; c++) { acc += f32(qk[q + c]) * f32(qk[k + c]); }
  return acc;
}

@compute @workgroup_size(${LINEAR_WORKGROUP})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let idx = linearIndex(wg, nwg, lid);
  if (idx >= p.batch * OUTPUTS) { return; }
  let b = idx / OUTPUTS;
  let raw = mapping[idx % OUTPUTS];
  if (raw < 4096u) {
    out[idx] = dotQK(b, raw / 64u, raw % 64u) * p.scale;
    return;
  }
  let r = raw - 4096u;
  let src = 48u + r / 24u;
  let dst = 56u + (r % 24u) / 3u;
  let piece = r % 3u;
  let k = (b * 64u + dst) * 2u * DEPTH + DEPTH;
  var offset = 0.0;
  for (var c = 0u; c < DEPTH; c++) { offset += f32(qk[k + c]) * (f32(promotion[c * 4u + piece]) + f32(promotion[c * 4u + 3u])); }
  out[idx] = dotQK(b, src, dst) * p.scale + offset;
}
`;
}

/**
 * The last layers of the value and moves-left heads in f32, one thread per position
 *
 * wdl = softmax(v · Wv + bv), written after the batch's policy; movesLeft = relu(m · Wm + bm), written after the WDL
 *
 * Bindings: 0 params {batch}, 1 v [B × hv], 2 Wv [hv × 3], 3 bv [3], 4 m [B × hm], 5 Wm [hm × 1], 6 bm [1], 7 out (f32)
 */
export function headsWgsl(valueHidden: number, movesLeftHidden: number, policyOutputs: number, precision: Precision = F32): string {
  return /* wgsl */ `
${header(precision)}
struct Params { batch: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> v: array<S>;
@group(0) @binding(2) var<storage, read> Wv: array<S>;
@group(0) @binding(3) var<storage, read> bv: array<S>;
@group(0) @binding(4) var<storage, read> m: array<S>;
@group(0) @binding(5) var<storage, read> Wm: array<S>;
@group(0) @binding(6) var<storage, read> bm: array<S>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;

const HV = ${valueHidden}u;
const HM = ${movesLeftHidden}u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= p.batch) { return; }
  var z = vec3f(f32(bv[0]), f32(bv[1]), f32(bv[2]));
  for (var k = 0u; k < HV; k++) {
    z += f32(v[b * HV + k]) * vec3f(f32(Wv[k * 3u]), f32(Wv[k * 3u + 1u]), f32(Wv[k * 3u + 2u]));
  }
  let e = exp(z - max(z.x, max(z.y, z.z)));
  let wdl = e / (e.x + e.y + e.z);
  let wdlBase = p.batch * ${policyOutputs}u + b * 3u;
  out[wdlBase] = wdl.x;
  out[wdlBase + 1u] = wdl.y;
  out[wdlBase + 2u] = wdl.z;
  var ml = f32(bm[0]);
  for (var k = 0u; k < HM; k++) { ml += f32(m[b * HM + k]) * f32(Wm[k]); }
  out[p.batch * ${policyOutputs + 3}u + b] = max(ml, 0.0);
}
`;
}

/** A grid of at most 65535 workgroups per dimension covering n workgroups, for kernels that linearize with num_workgroups */
export function gridFor(n: number): readonly [number, number] {
  const max = 65535;
  return n <= max ? [Math.max(n, 1), 1] : [max, Math.ceil(n / max)];
}
