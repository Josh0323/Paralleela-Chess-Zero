/**
 * Tier 2 function-level profiler for the Milestone 3 Step 0 batched-MCTS measurement (plan §2 Tier 2, §5)
 *
 * The benchmark wraps already-exported functions (through vi.doMock with importOriginal, and ChessState.prototype methods) with
 * wrap/wrapAsync. A wrapper calls the original with the same `this` and arguments and returns its result, or rethrows its error,
 * unchanged. While the profiler is disabled a wrapper is a single branch and a direct call
 *
 * Every probe records its call count, its inclusive time and the number of probe calls nested in it, under the key
 * `<segment>:<parent>><name>`:
 * - segment is set by the benchmark driver: 'gather' from runBatch's start until the evaluator is entered, 'evaluate' while the
 *   evaluator runs, 'post' after it settles; it is the segment at the probe's entry
 * - parent is the innermost enclosing probe, or 'batch' at the top level
 * This attributes, e.g., legalMoveIds calls inside readEvaluations (leaf validation) separately from those inside expandedNode
 *
 * The module has no imports, so mocking any search module can never create an import cycle through it
 */

const now = (): number => performance.now();

export type Segment = 'idle' | 'gather' | 'evaluate' | 'post';

export interface ProbeStat {
  calls: number;
  /** ms, summed over calls */
  inclusive: number;
  /** Probe calls nested anywhere below this probe, summed over calls */
  nested: number;
}

interface Frame {
  readonly name: string;
  readonly key: string;
  readonly start: number;
  nested: number;
}

export class Profiler {
  enabled = false;
  segment: Segment = 'idle';
  readonly #stack: Frame[] = [];
  #stats = new Map<string, ProbeStat>();

  get depth(): number {
    return this.#stack.length;
  }

  /** Returns the statistics gathered since the last take and starts a new set; the stack must be empty */
  take(): Map<string, ProbeStat> {
    if (this.#stack.length !== 0) throw new Error(`profiler: take() with ${this.#stack.length} open probes`);
    const out = this.#stats;
    this.#stats = new Map();
    return out;
  }

  enter(name: string): void {
    const parent = this.#stack.at(-1)?.name ?? 'batch';
    this.#stack.push({ name, key: `${this.segment}:${parent}>${name}`, start: now(), nested: 0 });
  }

  exit(): void {
    const end = now();
    const frame = this.#stack.pop();
    if (frame === undefined) throw new Error('profiler: exit() without a matching enter()');
    const inclusive = end - frame.start;
    let stat = this.#stats.get(frame.key);
    if (stat === undefined) {
      stat = { calls: 0, inclusive: 0, nested: 0 };
      this.#stats.set(frame.key, stat);
    }
    stat.calls++;
    stat.inclusive += inclusive;
    stat.nested += frame.nested;
    const parent = this.#stack.at(-1);
    if (parent !== undefined) parent.nested += 1 + frame.nested;
  }

  wrap<This, A extends unknown[], R>(name: string, fn: (this: This, ...args: A) => R): (this: This, ...args: A) => R {
    const profiler = this;
    return function (this: This, ...args: A): R {
      if (!profiler.enabled) return fn.apply(this, args);
      profiler.enter(name);
      try {
        return fn.apply(this, args);
      } finally {
        profiler.exit();
      }
    };
  }

  /** For functions returning a promise: the probe stays open until the promise settles; disabled, the original promise is returned */
  wrapAsync<This, A extends unknown[], R>(name: string, fn: (this: This, ...args: A) => Promise<R>): (this: This, ...args: A) => Promise<R> {
    const profiler = this;
    return function (this: This, ...args: A): Promise<R> {
      if (!profiler.enabled) return fn.apply(this, args);
      profiler.enter(name);
      let promise: Promise<R>;
      try {
        promise = fn.apply(this, args);
      } catch (error) {
        profiler.exit();
        throw error;
      }
      return promise.finally(() => profiler.exit());
    };
  }
}

/** The single profiler shared by the benchmark file and its module mocks */
export const profiler = new Profiler();

export interface Summary {
  readonly n: number;
  readonly median: number;
  readonly mean: number;
  readonly stdev: number;
  readonly cv: number;
  readonly min: number;
  readonly p10: number;
  readonly p90: number;
  readonly max: number;
}

/** The same statistics as test/gpu-bench/select.gpu-bench.ts (linear-interpolated quantiles, sample stdev) */
export function summarize(samples: readonly number[]): Summary {
  const s = [...samples].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return { n, median: NaN, mean: NaN, stdev: NaN, cv: NaN, min: NaN, p10: NaN, p90: NaN, max: NaN };
  const q = (p: number) => {
    const x = p * (n - 1);
    const lo = Math.floor(x);
    return s[lo]! + (s[Math.min(lo + 1, n - 1)]! - s[lo]!) * (x - lo);
  };
  const mean = s.reduce((a, b) => a + b, 0) / n;
  const stdev = n > 1 ? Math.sqrt(s.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  return { n, median: q(0.5), mean, stdev, cv: mean === 0 ? 0 : stdev / mean, min: s[0]!, p10: q(0.1), p90: q(0.9), max: s[n - 1]! };
}

export interface ProbeCalibration {
  /** ms per call recorded by a probe around an empty function: the overhead inside a probe's own window */
  readonly inWindowMs: Summary;
  /** ms per call added to the caller's wall time by an enabled probe: the overhead a parent's window absorbs per nested probe */
  readonly outerMs: Summary;
  readonly callsPerSample: number;
}

/**
 * Plan §5: the cost of an empty wrapper, so count × cost can be subtracted
 * Uses a private Profiler so the shared one is untouched
 */
export function calibrateProbe(callsPerSample = 100_000, samples = 15): ProbeCalibration {
  const p = new Profiler();
  let sink = 0;
  const bare = (x: number): number => x + 1;
  const wrapped = p.wrap('__calibration', bare);
  const inWindow: number[] = [];
  const outer: number[] = [];
  for (let s = -2; s < samples; s++) {
    p.enabled = false;
    let t = now();
    for (let i = 0; i < callsPerSample; i++) sink = bare(sink);
    const bareMs = now() - t;
    p.enabled = true;
    t = now();
    for (let i = 0; i < callsPerSample; i++) sink = wrapped(sink);
    const wrappedMs = now() - t;
    p.enabled = false;
    const stat = p.take().get('idle:batch>__calibration')!;
    // s < 0 are warm-up samples
    if (s < 0) continue;
    inWindow.push(stat.inclusive / stat.calls);
    outer.push((wrappedMs - bareMs) / callsPerSample);
  }
  if (sink === -1) throw new Error('unreachable');
  return { inWindowMs: summarize(inWindow), outerMs: summarize(outer), callsPerSample };
}

/** SHA-256 (hex) of the UTF-8 bytes of a string; equals `sha256` of the same text written to a file as UTF-8 */
export async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** SHA-256 of a JSON encoding that keeps −0 distinct from 0, for comparing search results across processes */
export function fingerprint(value: unknown): Promise<string> {
  return sha256Hex(JSON.stringify(value, (_, v: unknown) => (typeof v === 'number' && Object.is(v, -0) ? '-0' : v)));
}
