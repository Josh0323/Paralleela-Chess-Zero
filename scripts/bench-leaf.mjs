// CPU cost of preparing one search leaf, as BatchedMcts does it: play, status, legal moves, then the evaluator's CPU work
// The network returns constant outputs, so its cost is removed and only our CPU work is timed
// Usage: npm run bench:leaf

import { execFileSync } from 'node:child_process';
import { cpus } from 'node:os';
import { performance } from 'node:perf_hooks';

import { ChessState, LC0_POLICY_SIZE, Lc0Evaluator, createRng } from '../dist/index.js';

const PLIES = [20, 60, 120];
const ROOTS_PER_PLY = 8;
const LEAVES_PER_ROOT = 16;
const REPETITIONS = 5;

const freeNetwork = {
  async run(_planes, batch) {
    return { policy: new Float32Array(batch * LC0_POLICY_SIZE), wdl: new Float32Array(batch * 3).fill(1 / 3) };
  },
};
const evaluator = new Lc0Evaluator(freeNetwork);

// Seeded random games, so every run and every branch times the same positions
function randomGame(seed, plies) {
  const rng = createRng(seed);
  let state = ChessState.initial();
  while (state.ply < plies) {
    if (state.isTerminal()) return null;
    const moves = state.legalMoveIds();
    state = state.play(moves[Math.floor(rng() * moves.length)]);
  }
  return state.isTerminal() ? null : ChessState.fromSnapshot(state.snapshot());
}

function roots(plies) {
  const found = [];
  for (let seed = 1; found.length < ROOTS_PER_PLY; seed++) {
    const state = randomGame(plies * 1000 + seed, plies);
    if (state !== null) found.push(state);
  }
  return found;
}

function leafMoves(root) {
  const moves = root.legalMoveIds();
  const step = Math.max(1, Math.floor(moves.length / LEAVES_PER_ROOT));
  return moves.filter((_, i) => i % step === 0).slice(0, LEAVES_PER_ROOT);
}

async function timeRoot(root, samples) {
  const leaves = [];
  for (const move of leafMoves(root)) {
    const t0 = performance.now();
    const child = root.play(move);
    const t1 = performance.now();
    const ongoing = child.status().kind === 'ongoing';
    const t2 = performance.now();
    child.legalMoveIds();
    const t3 = performance.now();
    samples?.play.push(t1 - t0);
    samples?.status.push(t2 - t1);
    samples?.legal.push(t3 - t2);
    if (ongoing) leaves.push({ child, cost: t3 - t0 });
  }
  const t4 = performance.now();
  await evaluator.evaluate(leaves.map((leaf) => leaf.child));
  const perLeaf = (performance.now() - t4) / leaves.length;
  for (const leaf of leaves) {
    samples?.evaluator.push(perLeaf);
    samples?.total.push(leaf.cost + perLeaf);
  }
}

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const commit = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
console.log(`commit ${commit}, Node ${process.version}, ${cpus()[0]?.model ?? 'unknown CPU'}`);
console.log(`${ROOTS_PER_PLY} roots × ≤${LEAVES_PER_ROOT} leaves × ${REPETITIONS} repetitions per ply; median µs per leaf\n`);

const rows = [];
for (const plies of PLIES) {
  const states = roots(plies);
  for (const root of states) await timeRoot(root, null);
  const samples = { play: [], status: [], legal: [], evaluator: [], total: [] };
  for (let r = 0; r < REPETITIONS; r++) {
    for (const root of states) await timeRoot(root, samples);
  }
  const us = (key) => Math.round(median(samples[key]) * 1000);
  rows.push({ ply: plies, play: us('play'), status: us('status'), legal: us('legal'), evaluator: us('evaluator'), total: us('total'), leaves: samples.total.length });
}
console.table(rows);
