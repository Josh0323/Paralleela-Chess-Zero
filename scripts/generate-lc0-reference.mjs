// Records lc0's own network output for a fixed set of positions, as ground truth for the lc0 evaluator tests
// Writes test/fixtures/lc0-reference.ts. Needs the lc0 engine on PATH and the network's original .pb weights
// Usage: node scripts/generate-lc0-reference.mjs --weights path/to/t1-256x10-distilled-swa-2432500.pb
//
// Each position is searched with `go nodes 1`, so only the root is evaluated and VerboseMoveStats prints the raw network:
//   per legal move: lc0's policy index and P, a softmax over legal-move logits with PolicyTemperature=1
//     (lc0 computes it with FastExp and stores it in 16 bits, then prints 2 decimals of a percent)
//   per unvisited move: Q, which equals the root's raw network value W − L (5 decimals)
//   for the root: M, the moves-left head, and D. D is post-processed by lc0 and only approximately the raw draw probability
// The CPU BLAS backend computes in float32, so it is comparable with ONNX Runtime's CPU output

import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

const weightsArg = process.argv.indexOf('--weights');
const weights = weightsArg > 0 ? process.argv[weightsArg + 1] : undefined;
if (!weights) {
  console.error('usage: node scripts/generate-lc0-reference.mjs --weights <file.pb>');
  process.exit(1);
}

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const POSITIONS = [
  { name: 'start position', fen: START, moves: [] },
  { name: 'after 1.e4, black to move (board mirrored)', fen: START, moves: ['e2e4'] },
  { name: 'Ruy Lopez (full 8-position history)', fen: START, moves: 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6'.split(' ') },
  { name: 'both sides can castle, white to move', fen: START, moves: 'e2e4 e7e5 g1f3 g8f6 f1c4 f8c5'.split(' ') },
  { name: 'both sides can castle, black to move', fen: START, moves: 'e2e4 e7e5 g1f3 g8f6 f1c4 f8c5 d2d3'.split(' ') },
  { name: 'queenside castling available', fen: 'r3kbnr/pppqpppp/2n5/3p1b2/3P1B2/2N5/PPPQPPPP/R3KBNR w KQkq - 6 5', moves: [] },
  { name: 'FEN start, no moves (history padding)', fen: 'r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4', moves: [] },
  { name: 'FEN start with capturable en passant square', fen: 'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3', moves: [] },
  { name: 'FEN start plus two moves (partial padding)', fen: 'r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4', moves: ['e1g1', 'f8c5'] },
  { name: 'promotions incl. underpromotion, white', fen: '1r5k/P7/8/8/8/8/6K1/8 w - - 0 1', moves: [] },
  { name: 'promotions incl. underpromotion, black', fen: '8/6k1/8/8/8/8/p7/1R5K b - - 0 1', moves: [] },
  { name: 'repetition planes', fen: START, moves: 'g1f3 g8f6 f3g1 f6g8 g1f3 g8f6'.split(' ') },
  { name: 'high fifty-move counter', fen: '8/8/4k3/8/2R5/4K3/8/5r2 w - - 87 120', moves: [] },
  { name: 'middlegame', fen: 'r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8', moves: [] },
  { name: 'endgame, black to move', fen: '8/5pk1/6p1/8/3K4/8/5PPP/8 b - - 0 40', moves: [] },
  {
    name: 'FEN start with uncapturable en passant square',
    fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1',
    moves: [],
    knownDifference: 'ChessState.fromFen drops the uncapturable e3, but lc0 keeps it and takes back e2e4 in the padded history',
  },
  { name: 'start placement without castling rights (padded)', fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1', moves: [] },
  {
    name: 'placement repeats a position that had an en passant square (no repetition)',
    fen: 'rnbqkbnr/ppp1pppp/8/8/3p4/8/PPPPPPPP/RNBQKBNR w KQkq - 0 3',
    moves: 'e2e4 g8f6 g1f3 f6g8 f3g1'.split(' '),
  },
];

// lc0 prints its version banner on stderr
const help = spawnSync('lc0', ['--help'], { encoding: 'utf8' });
const version = `${help.stdout}${help.stderr}`.match(/v\d+\.\d+\.\d+\S*/)?.[0] ?? 'unknown';
const weightsSha = createHash('sha256').update(readFileSync(weights)).digest('hex');

const lc0 = spawn('lc0', [`--weights=${weights}`, '--backend=blas'], { stdio: ['pipe', 'pipe', 'ignore'] });
let buffer = '';
let lines = [];
let waiter = null;
lc0.stdout.on('data', (chunk) => {
  buffer += chunk;
  for (let nl = buffer.indexOf('\n'); nl >= 0; nl = buffer.indexOf('\n')) {
    const line = buffer.slice(0, nl).trim();
    buffer = buffer.slice(nl + 1);
    lines.push(line);
    if (waiter && (line.startsWith('bestmove') || line === 'readyok')) {
      const done = waiter;
      waiter = null;
      done(lines);
      lines = [];
    }
  }
});
const send = (command) => lc0.stdin.write(command + '\n');
const reply = () => new Promise((resolve) => (waiter = resolve));

send('uci');
send('setoption name VerboseMoveStats value true');
send('setoption name PolicyTemperature value 1.0');
send('isready');
await reply();

const results = [];
for (const position of POSITIONS) {
  send('ucinewgame');
  send(`position fen ${position.fen}${position.moves.length ? ` moves ${position.moves.join(' ')}` : ''}`);
  send('go nodes 1');
  const output = await reply();
  const policy = [];
  let value;
  let draw;
  let movesLeft;
  for (const line of output) {
    const move = /^info string (\S+)\s+\(\s*(\d+)\s*\).*\(P:\s*([\d.]+)%\)/.exec(line);
    if (move && move[1] !== 'node') policy.push({ lc0Move: move[1], index: Number(move[2]), percent: Number(move[3]) });
    const q = /^info string (?!node)\S+\s+\(.*N:\s+0 .*\(Q:\s*(-?[\d.]+)\)/.exec(line);
    if (q && value === undefined) value = Number(q[1]);
    const node = /^info string node .*\(D:\s*([\d.]+)\) \(M:\s*([\d.]+)\)/.exec(line);
    if (node) [draw, movesLeft] = [Number(node[1]), Number(node[2])];
  }
  if (value === undefined || draw === undefined || movesLeft === undefined || policy.length === 0) {
    throw new Error(`Could not parse lc0 output for ${position.name}`);
  }
  policy.sort((a, b) => a.index - b.index);
  results.push({ ...position, value, draw, movesLeft, policy });
  console.log(`${position.name}: ${policy.length} moves, V ${value}, M ${movesLeft}`);
}
send('quit');

const source = `/**
 * lc0's own network output for the lc0 evaluator tests, generated by scripts/generate-lc0-reference.mjs
 *
 * Engine: lc0 ${version}, CPU BLAS backend (float32), \`go nodes 1\`, VerboseMoveStats, PolicyTemperature=1
 * Weights: ${weights.split('/').pop()}, sha256 ${weightsSha}
 * The ONNX model under test was converted from these weights with \`lc0 leela2onnx\`
 * Values are exactly as printed by lc0: percent to 0.01, value to 1e-5, movesLeft to 0.1, draw to 0.001
 * value is W − L of the raw network; draw is lc0's post-processed root D, so it is only approximately the raw D
 */

export interface Lc0ReferencePosition {
  readonly name: string;
  readonly fen: string;
  readonly moves: readonly string[];
  /** Why this position is expected not to match, when it is a documented difference */
  readonly knownDifference?: string;
  readonly value: number;
  readonly draw: number;
  readonly movesLeft: number;
  /** Every legal move as lc0 printed it (castling as king-takes-rook), sorted by policy index */
  readonly policy: readonly { readonly lc0Move: string; readonly index: number; readonly percent: number }[];
}

export const LC0_REFERENCE_POSITIONS: readonly Lc0ReferencePosition[] = [
${results.map(formatPosition).join('\n')}
];
`;
writeFileSync(new URL('../test/fixtures/lc0-reference.ts', import.meta.url), source);

function formatPosition(position) {
  const text = (value) => `'${value.replaceAll("'", "\\'")}'`;
  const fields = [
    `    name: ${text(position.name)},`,
    `    fen: ${text(position.fen)},`,
    `    moves: [${position.moves.map(text).join(', ')}],`,
    ...(position.knownDifference ? [`    knownDifference: ${text(position.knownDifference)},`] : []),
    `    value: ${position.value},`,
    `    draw: ${position.draw},`,
    `    movesLeft: ${position.movesLeft},`,
    '    policy: [',
    ...position.policy.map((entry) => `      { lc0Move: '${entry.lc0Move}', index: ${entry.index}, percent: ${entry.percent} },`),
    '    ],',
  ];
  return `  {\n${fields.join('\n')}\n  },`;
}
console.log('wrote test/fixtures/lc0-reference.ts');
