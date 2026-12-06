// Endless engine-vs-engine match, headless: CPU tree + custom WebGPU kernels vs CPU tree + ONNX Runtime CPU (wasm), the
// same pairing the app makes with Compute set to Kernels and ONNX Runtime CPU. Colors alternate every game, and the first
// plies are sampled by visits as the app does when an engine plays both sides, so games differ
//
// A game whose result is clear is adjudicated: once both engines' searches favor the same side at --resign-wdl or more for
// --resign-plies plies in a row, that side wins with Termination "adjudicated"
//
// Usage: node scripts/run-selfplay-match.mjs [--time 2] [--batch 32] [--out match-results] [--resign-wdl 0.95] [--resign-plies 10]
// Each finished game is appended to <out>/games.jsonl and <out>/games.pgn; the running score goes to stdout

import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { Chess } from 'chess.js';
import * as ort from 'onnxruntime-web';

import { sampleByVisits } from '../app/controller.js';
import { ChessState, Lc0Evaluator, MUZERO_EXPLORATION, createOrtNetwork, createRng, hash32, parseLc0Options, puctSearch, type Side } from '../src/index.js';
import { readAttentionNetwork } from '../src/engine/lc0/attention-weights.js';
import { acquireDevice, type GpuLike } from '../src/gpu/device.js';
import { F16_MIXED, F32 } from '../src/gpu/lc0/kernels.wgsl.js';
import { createWebGpuLc0Network } from '../src/gpu/lc0/network.js';

const { values } = parseArgs({
  options: {
    time: { type: 'string', default: '2' },
    batch: { type: 'string', default: '32' },
    out: { type: 'string', default: 'match-results' },
    model: { type: 'string', default: '' },
    'resign-wdl': { type: 'string', default: '0.95' },
    'resign-plies': { type: 'string', default: '10' },
  },
});
const TIME_LIMIT_MS = Number(values.time) * 1000;
const BATCH_SIZE = Number(values.batch);
const OUT_DIR = values.out!;
const RESIGN_WDL = Number(values['resign-wdl']);
// Even, so each engine searched half of them
const RESIGN_PLIES = Number(values['resign-plies']);
// Same as app/game.ts
const MCTS_NODE_CAP = 1_000_000;
const RANDOM_OPENING_PLIES = 8;
const RANDOM_OPENING_TEMPERATURE = 0.5;
const RANDOM_OPENING_MIN_SHARE = 0.25;
const OPENING_SALT = 0x6f70656e;
const other = (side: Side): Side => (side === 'w' ? 'b' : 'w');

// Run from the repo root (scripts/run-selfplay-match.mjs does); the bundle lives elsewhere, so not import.meta.url
const root = process.cwd();
const manifest = JSON.parse(readFileSync(join(root, 'app', 'public', 'models.json'), 'utf8')) as {
  models: { id: string; name: string; url: string; game?: string; options?: Record<string, unknown> }[];
};
const chessModels = manifest.models.filter((m) => (m.game ?? 'chess') === 'chess');
const model = values.model ? chessModels.find((m) => m.id === values.model) : chessModels[0];
if (!model) throw new Error(`No chess model ${values.model} in app/public/models.json`);
const bytes = new Uint8Array(readFileSync(join(root, 'app', 'public', model.url)));
const options = parseLc0Options(model.options);

type EngineName = 'kernels' | 'ort-cpu';

async function kernelsEvaluator(): Promise<Lc0Evaluator> {
  const dawn = (await import('webgpu')) as unknown as { create(flags: string[]): unknown; globals: Record<string, unknown> };
  Object.assign(globalThis, dawn.globals);
  const { device } = await acquireDevice(dawn.create([]) as GpuLike, { powerPreference: 'high-performance', optionalFeatures: ['shader-f16'] });
  const f16 = device.features?.has('shader-f16') === true;
  const network = await createWebGpuLc0Network(device, readAttentionNetwork(bytes), { precision: f16 ? F16_MIXED : F32 });
  console.log(`kernels: ${f16 ? 'f16, mixed accumulation' : 'f32'}`);
  return new Lc0Evaluator(
    {
      run: (planes, batch) => network.run(planes, batch),
      async dispose() {
        await network.dispose();
        device.destroy();
      },
    },
    options,
  );
}

async function ortCpuEvaluator(): Promise<Lc0Evaluator> {
  ort.env.wasm.numThreads = 4;
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  console.log(`ort-cpu: wasm, ${ort.env.wasm.numThreads} threads`);
  return new Lc0Evaluator(createOrtNetwork(session, ort.Tensor), options);
}

const evaluators: Record<EngineName, Lc0Evaluator> = { kernels: await kernelsEvaluator(), 'ort-cpu': await ortCpuEvaluator() };

mkdirSync(OUT_DIR, { recursive: true });
const score: Record<EngineName, number> = { kernels: 0, 'ort-cpu': 0 };
const tally = { kernelsWins: 0, ortCpuWins: 0, draws: 0 };
// A restart continues the match recorded in games.jsonl
const gamesFile = join(OUT_DIR, 'games.jsonl');
const previous = existsSync(gamesFile)
  ? readFileSync(gamesFile, 'utf8').split('\n').filter(Boolean).map((line) => JSON.parse(line) as { winner: EngineName | null })
  : [];
for (const { winner } of previous) tallyResult(winner);

function tallyResult(winner: EngineName | null): void {
  if (winner === null) {
    score.kernels += 0.5;
    score['ort-cpu'] += 0.5;
    tally.draws++;
  } else {
    score[winner] += 1;
    if (winner === 'kernels') tally.kernelsWins++;
    else tally.ortCpuWins++;
  }
}
console.log(`${model.name}, ${TIME_LIMIT_MS / 1000}s per move, batch ${BATCH_SIZE}, CPU tree for both; writing to ${OUT_DIR}/`);

for (let game = previous.length + 1; ; game++) {
  const players: Record<Side, EngineName> = game % 2 === 1 ? { w: 'kernels', b: 'ort-cpu' } : { w: 'ort-cpu', b: 'kernels' };
  const seed = crypto.getRandomValues(new Uint32Array(1))[0]!;
  const started = new Date();
  const nodes: Record<Side, number[]> = { w: [], b: [] };
  let state = ChessState.initial();
  // The side both engines' searches have favored for the last `streak` plies
  let favored: Side | null = null;
  let streak = 0;
  let adjudicated: Side | null = null;
  while (!state.isTerminal()) {
    const side = state.sideToMove;
    const result = await puctSearch(
      state,
      { nodes: MCTS_NODE_CAP, timeLimitMs: TIME_LIMIT_MS, exploration: MUZERO_EXPLORATION, unvisitedValue: 0, seed: hash32(seed + state.ply), batchSize: BATCH_SIZE },
      evaluators[players[side]],
    );
    let move = result.move;
    if (state.ply < RANDOM_OPENING_PLIES) {
      const random = createRng(hash32(seed ^ OPENING_SALT) + state.ply);
      move = (sampleByVisits(result.children, random, RANDOM_OPENING_TEMPERATURE, RANDOM_OPENING_MIN_SHARE) ?? move) as typeof move;
    }
    nodes[side].push(result.nodes);
    state = state.play(move);
    // rootWdl is from the mover's side; an only-move result has none and leaves the streak as it was
    const wdl = result.rootWdl;
    if (wdl !== null) {
      const now = wdl.w >= RESIGN_WDL ? side : wdl.l >= RESIGN_WDL ? other(side) : null;
      streak = now !== null && now === favored ? streak + 1 : now === null ? 0 : 1;
      favored = now;
      if (streak >= RESIGN_PLIES && !state.isTerminal()) {
        adjudicated = favored;
        break;
      }
    }
  }

  const status = state.status();
  const winningSide = adjudicated ?? (status.kind === 'checkmate' ? status.winner : null);
  const pgnResult = winningSide === null ? '1/2-1/2' : winningSide === 'w' ? '1-0' : '0-1';
  const reason = adjudicated !== null ? 'adjudicated' : status.kind === 'checkmate' ? 'checkmate' : status.kind === 'draw' ? status.reasons.join(', ') : 'unknown';
  const winner = winningSide === null ? null : players[winningSide];
  tallyResult(winner);

  const uci = state.history();
  const chess = new Chess();
  for (const m of uci) chess.move(m);
  const mean = (xs: number[]) => Math.round(xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length));
  chess.setHeader('Event', `kernels vs ort-cpu, ${TIME_LIMIT_MS / 1000}s/move, batch ${BATCH_SIZE}`);
  chess.setHeader('Round', String(game));
  chess.setHeader('Date', started.toISOString().slice(0, 10).replace(/-/g, '.'));
  chess.setHeader('White', players.w);
  chess.setHeader('Black', players.b);
  chess.setHeader('Result', pgnResult);
  chess.setHeader('Termination', reason);
  const pgn = chess.pgn();
  const record = {
    game,
    date: started.toISOString(),
    seed,
    white: players.w,
    black: players.b,
    result: pgnResult,
    winner,
    reason,
    ...(adjudicated === null ? {} : { adjudication: { wdl: RESIGN_WDL, plies: RESIGN_PLIES } }),
    plies: uci.length,
    meanNodes: { [players.w]: mean(nodes.w), [players.b]: mean(nodes.b) },
    moves: uci,
    pgn,
  };
  appendFileSync(gamesFile, `${JSON.stringify(record)}\n`);
  appendFileSync(join(OUT_DIR, 'games.pgn'), `${pgn}\n\n`);

  const played = tally.kernelsWins + tally.ortCpuWins + tally.draws;
  console.log(
    `game ${game}: ${players.w} (w) vs ${players.b} (b) ${pgnResult} by ${reason} in ${uci.length} plies, nodes/move ` +
      `${players.w} ${mean(nodes.w)} ${players.b} ${mean(nodes.b)} | kernels ${score.kernels}/${played} ` +
      `(+${tally.kernelsWins} -${tally.ortCpuWins} =${tally.draws})`,
  );
}
