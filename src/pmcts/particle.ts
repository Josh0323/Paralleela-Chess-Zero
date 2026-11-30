/**
 * ParticleMcts: the CPU float64 reference for PMCTS v4 Algorithm 2 (docs/MILESTONE3_PHASE_B_PMCTS_SPEC.md §2, §12.3)
 *
 * One iteration, in Alg. 2 order:
 *   steps 4–6   weighted selection by a ParticleSelector over the integer snapshot; log w = Σ log π_i − log q̂ (Eq. 7, §12.2)
 *   step 8      expansion of the unique leaves, with one evaluator call
 *   steps 9–10  retrospective reweighting with π_{i+1} on post-expansion statistics (Eq. 10, B4)
 *   step 11     deduplication
 *   steps 12–14 per-node normalization, ν and ESS, and the Eq. 9 update
 *   then        new policies and thresholds for every changed node (the next iteration's snapshot, §5.3)
 *
 * The selector is the only pluggable part, so CPU and GPU searches share every other line (B-R2)
 * Nothing in the tree changes until the evaluator has returned, so a failed evaluation leaves the search unchanged
 */

import { compareMoveIds, type MoveId } from '../chess/move.js';
import { ChessState } from '../chess/state.js';
import type { Color } from '../chess/types.js';
import type { Evaluator } from '../engine/contract.js';
import { hash32 } from '../engine/rng.js';
import { readEvaluations } from '../mcts/evaluation.js';
import { terminalValue } from '../search/value.js';
import { deduplicate, nodeBackups, updatedStatistics, type MergedParticle, type NodeBackup } from './backup.js';
import { DEFAULT_MAX_DEPTH, END_LEAF, END_TERMINAL, MAX_EDGES_PER_NODE, PMCTS_ETA, type PmctsAblation } from './config.js';
import { PmctsError } from './errors.js';
import { nodePolicy, type ChildStats, type NodePolicy } from './policy.js';
import { cpuSelector, type ParticleSelector, type SelectionResult } from './select-cpu.js';
import { assertCounterRange, quantizeProposal } from './thresholds.js';
import { FlatTree, type PmctsNode } from './tree.js';

export interface ParticleMctsOptions {
  /** N, particles per iteration */
  readonly particles: number;
  /** M, the iteration budget; the tree is allocated for N·M + 1 nodes (Alg. 2 step 1) */
  readonly iterations: number;
  /** u32 seed; the RNG key is hash32(seed) */
  readonly seed: number;
  /** D, per-particle path capacity */
  readonly maxDepth?: number;
  /** Defaults to the CPU selector */
  readonly selector?: ParticleSelector;
  /** Test-only ablations (config.ts) */
  readonly ablation?: PmctsAblation;
}

/** The selector-side sizes of a search, for allocating GPU buffers before the search exists */
export interface ParticleCapacity {
  readonly nodes: number;
  readonly edges: number;
  readonly particles: number;
  readonly maxDepth: number;
}

export function particleCapacity(options: Pick<ParticleMctsOptions, 'particles' | 'iterations' | 'maxDepth'>): ParticleCapacity {
  const nodes = options.particles * options.iterations + 1;
  return Object.freeze({ nodes, edges: nodes * MAX_EDGES_PER_NODE, particles: options.particles, maxDepth: options.maxDepth ?? DEFAULT_MAX_DEPTH });
}

/** Per-node snapshot of iteration i: the target and the quantized proposal actually sampled (§12.2) */
interface Snapshot {
  readonly policy: NodePolicy;
  readonly logQuantized: readonly number[];
}

export interface ParticleRecord {
  readonly particle: number;
  readonly slots: readonly number[];
  readonly end: 'leaf' | 'terminal';
  /** Σ_t log π_i(a_t|s_t) − log q̂_i(a_t|s_t) */
  readonly selectionLogWeight: number;
  /** After retrospective reweighting (equal to selectionLogWeight when not reweighted) */
  readonly logWeight: number;
  readonly reweighted: boolean;
}

export interface IterationTrace {
  readonly iteration: number;
  readonly particles: readonly ParticleRecord[];
  readonly survivors: readonly MergedParticle[];
  /** Indices of nodes created this iteration, in creation order (ascending leaf slot) */
  readonly created: readonly number[];
  /** States sent to the evaluator in this iteration's single call; 0 means no call */
  readonly evaluated: number;
  readonly backups: readonly NodeBackup[];
}

export interface PmctsNodeView {
  readonly index: number;
  readonly parent: number;
  readonly action: MoveId | null;
  readonly kind: 'expanded' | 'terminal';
  readonly rawValue: number;
  readonly v: number;
  readonly M: number;
  readonly children: readonly number[];
}

export interface PmctsRootChild {
  readonly move: MoveId;
  readonly prior: number;
  /** M(s_1, a); 0 when unvisited */
  readonly visits: number;
  /** q(s_1, a) from the root's side to move, null when unvisited */
  readonly q: number | null;
  /** π_search(a|s_1) = I_reg(π_θ, q)(s_1), Eq. 50 with B2 */
  readonly searchPolicy: number;
  /** π̄(a|s_1), Eq. 51: π_search restricted to visited actions */
  readonly visitedPolicy: number;
}

export interface PmctsRootOutput {
  /** argmax π̄; ties to larger M, then smaller MoveId (Project) */
  readonly move: MoveId;
  /** V_search(s_1) = Σ π̄ q, Eq. 50 */
  readonly value: number;
  readonly children: readonly PmctsRootChild[];
}

/** perspective(v, from, to): v for the same player, −v for the opponent (B1); used for running means and leaf values alike */
function perspective(value: number, from: Color, to: Color): number {
  if (value === 0) return 0;
  return from === to ? value : -value;
}

export class ParticleMcts {
  readonly rootState: ChessState;
  readonly particles: number;
  readonly iterationBudget: number;
  readonly maxDepth: number;
  readonly seed: number;
  readonly eta: number;
  readonly retrospective: boolean;
  readonly selector: ParticleSelector;
  readonly flat: FlatTree;
  readonly #evaluator: Evaluator;
  readonly #key: number;
  readonly #nodes: PmctsNode[] = [];
  readonly #snapshots: Snapshot[] = [];
  #iteration = 0;
  #pending = false;
  #failed: unknown = null;

  private constructor(root: ChessState, evaluator: Evaluator, options: Required<Omit<ParticleMctsOptions, 'ablation'>>, ablation: PmctsAblation) {
    this.rootState = root;
    this.#evaluator = evaluator;
    this.particles = options.particles;
    this.iterationBudget = options.iterations;
    this.maxDepth = options.maxDepth;
    this.seed = options.seed;
    this.selector = options.selector;
    this.eta = ablation.eta ?? PMCTS_ETA;
    this.retrospective = ablation.retrospectiveReweighting ?? true;
    this.#key = hash32(options.seed >>> 0);
    this.flat = new FlatTree(particleCapacity(options).nodes);
  }

  /**
   * Validates options, evaluates the root (Alg. 2 step 2) and builds the first snapshot
   *
   * @throws PmctsError 'invalid-options', 'terminal-root' or 'rng-range'; evaluator errors pass through as MctsError
   */
  static async create(root: ChessState, evaluator: Evaluator, options: ParticleMctsOptions): Promise<ParticleMcts> {
    if (!(root instanceof ChessState)) throw new PmctsError('invalid-options', 'The search root must be a ChessState');
    if (typeof evaluator !== 'object' || evaluator === null || typeof evaluator.evaluate !== 'function') {
      throw new PmctsError('invalid-options', 'The evaluator must be an object with an evaluate method');
    }
    const { particles, iterations, seed } = options;
    const maxDepth = options.maxDepth ?? DEFAULT_MAX_DEPTH;
    for (const [name, value, min] of [['particles', particles, 1], ['iterations', iterations, 1], ['maxDepth', maxDepth, 1]] as const) {
      if (!Number.isSafeInteger(value) || value < min) throw new PmctsError('invalid-options', `${name} must be a safe integer ≥ ${min}, received ${String(value)}`);
    }
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) throw new PmctsError('invalid-options', `seed must be a u32, received ${String(seed)}`);
    const selector = options.selector ?? cpuSelector;
    if (typeof selector !== 'object' || selector === null || typeof selector.select !== 'function') {
      throw new PmctsError('invalid-options', 'selector must have a select method');
    }
    const ablation = options.ablation ?? {};
    if (ablation.eta !== undefined && !(ablation.eta > 0 && Number.isFinite(ablation.eta))) {
      throw new PmctsError('invalid-options', `ablation.eta must be finite and positive, received ${ablation.eta}`);
    }
    // Every iteration of the budget must have distinct draw counters (§5.2)
    assertCounterRange(iterations - 1, particles, maxDepth);
    const status = root.status();
    if (status.kind !== 'ongoing') throw new PmctsError('terminal-root', `Cannot search a finished game (${root.fen()})`);

    const search = new ParticleMcts(root, evaluator, { particles, iterations, seed, maxDepth, selector }, ablation);
    const [evaluation] = await readEvaluations([root], evaluator);
    const node = search.#append(root, null, -1, 'expanded', evaluation!.value, evaluation!.priors);
    search.#refreshSnapshot(node);
    return search;
  }

  get iterations(): number {
    return this.#iteration;
  }

  get nodeCount(): number {
    return this.#nodes.length;
  }

  /** Runs Alg. 2 steps 4–14 once */
  async runIteration(): Promise<IterationTrace> {
    if (this.#pending) throw new PmctsError('reentrant-call', 'An iteration is already pending on this search');
    if (this.#failed !== null) throw new PmctsError('invariant-violation', 'The search failed earlier and cannot continue', { cause: this.#failed });
    if (this.#iteration >= this.iterationBudget) {
      throw new PmctsError('budget-exhausted', `All ${this.iterationBudget} iterations of the tree's capacity have run`);
    }
    this.#pending = true;
    try {
      return await this.#iterate();
    } finally {
      this.#pending = false;
    }
  }

  async run(count: number = this.iterationBudget - this.#iteration): Promise<IterationTrace[]> {
    const out: IterationTrace[] = [];
    for (let k = 0; k < count; k++) out.push(await this.runIteration());
    return out;
  }

  async #iterate(): Promise<IterationTrace> {
    const i = this.#iteration;
    const N = this.particles;
    const D = this.maxDepth;

    // Steps 4–6: weighted selection
    const dirty = this.flat.takeDirty();
    let selection: SelectionResult;
    try {
      selection = await this.selector.select({ tree: this.flat, dirty, iteration: i, particles: N, maxDepth: D, key: this.#key });
    } catch (error) {
      this.flat.restoreDirty(dirty);
      throw error;
    }
    const walks = this.#readSelection(selection);

    // Step 8: expansion. Evaluate first; mutate only after the evaluator has succeeded
    const leafSlots = [...new Set(walks.filter((w) => w.end === 'leaf').map((w) => w.finalSlot))].sort((a, b) => a - b);
    const pending = leafSlots.map((slot) => {
      const walk = walks.find((w) => w.finalSlot === slot)!;
      const parent = walk.nodes.at(-1)!;
      const edge = slot - parent.edgeStart;
      const state = parent.state.play(parent.actions[edge]!);
      return { slot, parent, edge, state, status: state.status() };
    });
    const toEvaluate = pending.filter((p) => p.status.kind === 'ongoing');
    const evaluations = toEvaluate.length > 0 ? await readEvaluations(toEvaluate.map((p) => p.state), this.#evaluator) : [];
    // From here on, a throw means a bug, not an input fault, and poisons the search
    try {
      return this.#commit(i, walks, pending, toEvaluate, evaluations);
    } catch (error) {
      this.#failed = error;
      throw error;
    }
  }

  #commit(
    i: number,
    walks: readonly Walk[],
    pending: readonly { slot: number; parent: PmctsNode; edge: number; state: ChessState; status: ReturnType<ChessState['status']> }[],
    toEvaluate: readonly { slot: number }[],
    evaluations: readonly { readonly value: number; readonly priors: readonly number[] }[],
  ): IterationTrace {
    const evaluationOf = new Map(toEvaluate.map((p, k) => [p.slot, evaluations[k]!]));
    const created: number[] = [];
    const newSlots = new Set<number>();
    for (const p of pending) {
      let child: PmctsNode;
      if (p.status.kind === 'ongoing') {
        const evaluation = evaluationOf.get(p.slot)!;
        child = this.#append(p.state, p.parent, p.edge, 'expanded', evaluation.value, evaluation.priors);
      } else {
        child = this.#append(p.state, p.parent, p.edge, 'terminal', terminalValue(p.status, p.state.sideToMove).value, []);
      }
      created.push(child.index);
      newSlots.add(p.slot);
    }

    // Steps 9–10: retrospective reweighting with π_{i+1}(·|s_T) on post-expansion, pre-backup statistics (B4)
    const parentsWithNew = new Set(pending.map((p) => p.parent));
    const postPolicy = new Map<PmctsNode, NodePolicy>();
    if (this.retrospective) for (const parent of parentsWithNew) postPolicy.set(parent, this.#policyOf(parent));
    const records: ParticleRecord[] = walks.map((walk) => {
      let logWeight = walk.selectionLogWeight;
      const reweighted = this.retrospective && newSlots.has(walk.finalSlot);
      if (reweighted) {
        const parent = walk.nodes.at(-1)!;
        const edge = walk.finalSlot - parent.edgeStart;
        const before = this.#snapshots[parent.index]!.policy.logTarget[edge]!;
        const after = postPolicy.get(parent)!.logTarget[edge]!;
        if (!Number.isFinite(before) || !Number.isFinite(after)) throw new PmctsError('invariant-violation', 'Reweighting a zero-probability action');
        logWeight = logWeight + after - before;
      }
      return Object.freeze({
        particle: walk.particle,
        slots: Object.freeze([...walk.slots]),
        end: walk.end,
        selectionLogWeight: walk.selectionLogWeight,
        logWeight,
        reweighted,
      });
    });

    // Step 11: deduplication by final edge
    const survivors = deduplicate(records.map((r) => ({ particle: r.particle, finalSlot: walks[r.particle]!.finalSlot, logWeight: r.logWeight })));

    // Steps 12–13: per-node normalization, ν and ESS (B3 as amended, §12.6)
    // A frontier trajectory is s_1 … s_T: its new leaf s_{T+1} keeps M = 1 and is not updated this iteration (p. 6).
    // A terminal trajectory, which ends at a terminal node that existed before the batch, also contains that node (App. D.1),
    // with its exact value as return
    const trajectories = survivors.map((s) => {
      const walk = walks[s.particle]!;
      const leaf = this.#nodes[this.flat.child[s.finalSlot]!]!;
      const leafPlayer = leaf.state.sideToMove;
      const nodes = walk.nodes.map((n) => n.index);
      const returns = walk.nodes.map((n) => perspective(leaf.rawValue, leafPlayer, n.state.sideToMove));
      if (walk.end === 'terminal') {
        if (leaf.kind !== 'terminal' || newSlots.has(s.finalSlot)) throw new PmctsError('invariant-violation', 'A terminal trajectory must end at a pre-batch terminal node');
        nodes.push(leaf.index);
        returns.push(leaf.rawValue);
      }
      return { logWeight: s.logWeight, nodes, returns };
    });
    const backups = nodeBackups(trajectories);

    // Step 14: Eq. 9. A terminal node's return is its own exact value, so v is unchanged; this is asserted, not assumed
    for (const b of backups) {
      const node = this.#nodes[b.node]!;
      const next = updatedStatistics(node.v, node.M, b);
      if (node.kind === 'terminal') {
        if (b.nu !== node.rawValue || next.v !== node.rawValue) {
          throw new PmctsError('invariant-violation', `Terminal node ${node.index} would change value: ν = ${b.nu}, v = ${next.v}, exact ${node.rawValue}`);
        }
        node.M = next.M;
      } else {
        node.v = next.v;
        node.M = next.M;
      }
    }

    // Next snapshot: every expanded node whose children changed (all backed-up expanded nodes) and every new expanded node (§5.3)
    for (const b of backups) {
      const node = this.#nodes[b.node]!;
      if (node.kind === 'expanded') this.#refreshSnapshot(node);
    }
    for (const index of created) {
      const node = this.#nodes[index]!;
      if (node.kind === 'expanded') this.#refreshSnapshot(node);
    }

    this.#iteration = i + 1;
    return Object.freeze({
      iteration: i,
      particles: Object.freeze(records),
      survivors: Object.freeze(survivors),
      created: Object.freeze(created),
      evaluated: evaluationOf.size,
      backups: Object.freeze(backups),
    });
  }

  /** Structural validation of a selector's output (§7), and the Eq. 7 log-weights */
  #readSelection(selection: SelectionResult): Walk[] {
    const N = this.particles;
    const D = this.maxDepth;
    const { paths, lengths, ends } = selection;
    if (!(paths instanceof Uint32Array) || paths.length !== N * D || !(lengths instanceof Uint32Array) || lengths.length !== N || !(ends instanceof Uint32Array) || ends.length !== N) {
      throw new PmctsError('invalid-selection', 'Selector output has the wrong shape');
    }
    const walks: Walk[] = [];
    for (let n = 0; n < N; n++) {
      const length = lengths[n]!;
      if (length < 1 || length > D) throw new PmctsError('invalid-selection', `Particle ${n} has length ${length}`);
      const nodes: PmctsNode[] = [];
      const slots: number[] = [];
      let node = this.#nodes[0]!;
      let logWeight = 0;
      for (let t = 0; t < length; t++) {
        const slot = paths[n * D + t]!;
        const edge = slot - node.edgeStart;
        if (node.kind !== 'expanded' || edge < 0 || edge >= node.actions.length) {
          throw new PmctsError('invalid-selection', `Particle ${n} step ${t}: slot ${slot} is not an edge of node ${node.index}`);
        }
        const snapshot = this.#snapshots[node.index]!;
        const target = snapshot.policy.logTarget[edge]!;
        const proposal = snapshot.logQuantized[edge]!;
        if (!Number.isFinite(proposal) || !Number.isFinite(target)) {
          throw new PmctsError('invalid-selection', `Particle ${n} sampled zero-mass edge ${edge} of node ${node.index}`);
        }
        logWeight += target - proposal;
        nodes.push(node);
        slots.push(slot);
        const child = node.children[edge]!;
        const last = t === length - 1;
        if (!last) {
          if (child === null || child.kind !== 'expanded') throw new PmctsError('invalid-selection', `Particle ${n} continues past slot ${slot}`);
          node = child;
        } else {
          const expected = child === null ? END_LEAF : child.kind === 'terminal' ? END_TERMINAL : -1;
          if (expected === -1 || ends[n] !== expected) throw new PmctsError('invalid-selection', `Particle ${n} ends incorrectly at slot ${slot}`);
        }
      }
      for (let t = length; t < D; t++) {
        if (paths[n * D + t] !== 0) throw new PmctsError('invalid-selection', `Particle ${n} has data past its length`);
      }
      walks.push({ particle: n, nodes, slots, finalSlot: slots.at(-1)!, end: ends[n] === END_LEAF ? 'leaf' : 'terminal', selectionLogWeight: logWeight });
    }
    return walks;
  }

  #append(state: ChessState, parent: PmctsNode | null, parentEdge: number, kind: 'expanded' | 'terminal', rawValue: number, priors: readonly number[]): PmctsNode {
    const actions = kind === 'expanded' ? state.legalMoveIds() : [];
    if (actions.length !== priors.length) throw new PmctsError('invariant-violation', 'Priors are not aligned with the legal moves');
    const { index, edgeStart } = this.flat.addNode(kind, actions.length);
    const node: PmctsNode = {
      index,
      state,
      kind,
      parent,
      parentEdge,
      rawValue,
      actions,
      priors: Object.freeze([...priors]),
      edgeStart,
      children: new Array<PmctsNode | null>(actions.length).fill(null),
      v: rawValue,
      M: 1,
    };
    this.#nodes.push(node);
    if (parent !== null) {
      parent.children[parentEdge] = node;
      this.flat.setChild(parent, parentEdge, index);
    }
    return node;
  }

  #policyOf(node: PmctsNode): NodePolicy {
    const children: (ChildStats | null)[] = node.children.map((c) =>
      c === null ? null : { q: perspective(c.v, c.state.sideToMove, node.state.sideToMove), visits: c.M },
    );
    return nodePolicy({ priors: node.priors, rawValue: node.rawValue, children, eta: this.eta });
  }

  #refreshSnapshot(node: PmctsNode): void {
    const policy = this.#policyOf(node);
    const { thresholds, logQuantized } = quantizeProposal(policy.logTarget, policy.logProposal);
    this.#snapshots[node.index] = Object.freeze({ policy, logQuantized });
    this.flat.setThresholds(node, thresholds);
  }

  /** Eqs. 50–51 at the root, with I_reg (B2) */
  rootOutput(): PmctsRootOutput {
    const root = this.#nodes[0]!;
    const policy = this.#policyOf(root);
    const searchPolicy = policy.logTarget.map((l) => Math.exp(l));
    const visitedMass = root.children.reduce((sum, c, a) => (c === null ? sum : sum + searchPolicy[a]!), 0);
    const children: PmctsRootChild[] = root.actions.map((move, a) => {
      const c = root.children[a]!;
      return Object.freeze({
        move,
        prior: root.priors[a]!,
        visits: c === null ? 0 : c.M,
        q: c === null ? null : perspective(c.v, c.state.sideToMove, root.state.sideToMove),
        searchPolicy: searchPolicy[a]!,
        visitedPolicy: c === null || visitedMass === 0 ? 0 : searchPolicy[a]! / visitedMass,
      });
    });
    const visited = children.filter((c) => c.visits > 0);
    if (visited.length === 0) {
      // Before any iteration π̄ is undefined (Eq. 51 has no support); fall back to the highest prior (Project)
      const best = [...children].sort((x, y) => y.prior - x.prior || compareMoveIds(x.move, y.move))[0]!;
      return Object.freeze({ move: best.move, value: root.v, children: Object.freeze(children) });
    }
    const best = [...visited].sort((x, y) => y.visitedPolicy - x.visitedPolicy || y.visits - x.visits || compareMoveIds(x.move, y.move))[0]!;
    const value = visited.reduce((sum, c) => sum + c.visitedPolicy * c.q!, 0);
    return Object.freeze({ move: best.move, value, children: Object.freeze(children) });
  }

  /** Every node in allocation order; plain data, deterministic for a given search */
  describe(): readonly PmctsNodeView[] {
    return this.#nodes.map((n) =>
      Object.freeze({
        index: n.index,
        parent: n.parent === null ? -1 : n.parent.index,
        action: n.parent === null ? null : n.parent.actions[n.parentEdge]!,
        kind: n.kind,
        rawValue: n.rawValue,
        v: n.v,
        M: n.M,
        children: Object.freeze(n.children.map((c) => (c === null ? -1 : c.index))),
      }),
    );
  }

  /** The current target policy of a node (test access) */
  policyOfNode(index: number): NodePolicy {
    const node = this.#nodes[index];
    if (node === undefined) throw new PmctsError('invalid-options', `No node ${index}`);
    return this.#policyOf(node);
  }

  /** The snapshot used by the next selection (test access) */
  snapshotOfNode(index: number): { readonly logTarget: readonly number[]; readonly logQuantized: readonly number[] } | undefined {
    const s = this.#snapshots[index];
    return s === undefined ? undefined : { logTarget: s.policy.logTarget, logQuantized: s.logQuantized };
  }

  /** The node's state (test access) */
  stateOfNode(index: number): ChessState {
    const node = this.#nodes[index];
    if (node === undefined) throw new PmctsError('invalid-options', `No node ${index}`);
    return node.state;
  }
}

interface Walk {
  readonly particle: number;
  readonly nodes: readonly PmctsNode[];
  readonly slots: readonly number[];
  readonly finalSlot: number;
  readonly end: 'leaf' | 'terminal';
  readonly selectionLogWeight: number;
}
