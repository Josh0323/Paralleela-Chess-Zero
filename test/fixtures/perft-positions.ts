/**
 * Perft reference positions and expected counts
 *
 * Source: Chess Programming Wiki, "Perft Results", https://www.chessprogramming.org/Perft_Results
 * Accessed 2026-11-08 while the site was serving "a temporary, read-only recovery of the chessprogrammingwiki"
 * The page shows no last-modified date
 * Every number below was transcribed from that page, not computed by this project
 * These counts are independent of chess.js because they were produced by other engines and published by third parties
 *
 * The tally helper counts Captures, E.p., Castles, Promotions, Checks, and Checkmates over the moves made at the final ply
 * It counts en passant as a capture and counts discovered and double checks as checks
 * These counting conventions are this project's reading of the CPW columns, and every published tally below is reproduced under them
 */

export interface PerftTally {
  readonly nodes: number;
  readonly captures: number;
  readonly enPassant: number;
  readonly castles: number;
  readonly promotions: number;
  readonly checks: number;
  readonly checkmates: number;
}

export interface PerftPosition {
  readonly name: string;
  readonly fen: string;
  /** Why the position is in the suite */
  readonly exercises: string;
  /** Provenance credited by the CPW page */
  readonly credit: string;
  /** Full per-depth tallies from CPW, keyed by depth */
  readonly tallies: Readonly<Record<number, PerftTally>>;
  /** Node-only counts from CPW for depths where the full tally is too slow or not published */
  readonly nodes: Readonly<Record<number, number>>;
}

const tally = (
  nodes: number,
  captures: number,
  enPassant: number,
  castles: number,
  promotions: number,
  checks: number,
  checkmates: number,
): PerftTally => ({ nodes, captures, enPassant, castles, promotions, checks, checkmates });

export const INITIAL_POSITION: PerftPosition = {
  name: 'Initial position',
  fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  exercises: 'baseline move generation and the first checks at depth 3',
  credit: 'CPW "Initial Position" table',
  tallies: {
    1: tally(20, 0, 0, 0, 0, 0, 0),
    2: tally(400, 0, 0, 0, 0, 0, 0),
    3: tally(8902, 34, 0, 0, 0, 12, 0),
  },
  nodes: { 4: 197281 },
};

// CPW prints this FEN without the halfmove and fullmove fields, so '0 1' was appended
// The counters cannot change perft results because perft does not stop at draws by rule
export const KIWIPETE: PerftPosition = {
  name: 'Position 2 (Kiwipete)',
  fen: 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
  exercises: 'castling on both sides for both colors, en passant at depth 2, and dense tactics',
  credit: 'CPW "Position 2", also known as Kiwipete by Peter McKenzie',
  tallies: {
    1: tally(48, 8, 0, 2, 0, 0, 0),
    2: tally(2039, 351, 1, 91, 0, 3, 0),
  },
  nodes: { 3: 97862 },
};

export const POSITION_3: PerftPosition = {
  name: 'Position 3',
  fen: '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',
  exercises: 'en passant including discovered checks along the fifth rank',
  credit: 'CPW "Position 3"',
  tallies: {
    1: tally(14, 1, 0, 0, 0, 2, 0),
    2: tally(191, 14, 0, 0, 0, 10, 0),
    3: tally(2812, 209, 2, 0, 0, 267, 0),
  },
  nodes: { 4: 43238 },
};

export const POSITION_4: PerftPosition = {
  name: 'Position 4',
  fen: 'r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1',
  exercises: 'promotions including underpromotions and capture-promotions, plus black castling',
  credit: 'CPW "Position 4"',
  tallies: {
    1: tally(6, 0, 0, 0, 0, 0, 0),
    2: tally(264, 87, 0, 6, 48, 10, 0),
    3: tally(9467, 1021, 4, 0, 120, 38, 22),
  },
  nodes: {},
};

export const POSITION_4_MIRRORED: PerftPosition = {
  name: 'Position 4 (mirrored)',
  fen: 'r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1',
  exercises: 'the same tactics with colors reversed, which catches color-asymmetric bugs',
  credit: 'CPW "Position 4", stated there to have "the same perft results"',
  tallies: {
    1: tally(6, 0, 0, 0, 0, 0, 0),
    2: tally(264, 87, 0, 6, 48, 10, 0),
    3: tally(9467, 1021, 4, 0, 120, 38, 22),
  },
  nodes: {},
};

export const POSITION_5: PerftPosition = {
  name: 'Position 5',
  fen: 'rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8',
  exercises: 'promotion with capture next to an uncastled king, which CPW reports caught old engine bugs',
  credit: 'CPW "Position 5", results credited to Steven Edwards, July 18, 2015',
  tallies: {},
  nodes: { 1: 44, 2: 1486, 3: 62379 },
};

export const POSITION_6: PerftPosition = {
  name: 'Position 6',
  fen: 'r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10',
  exercises: 'a quiet symmetric middlegame with pins',
  credit: 'CPW "Position 6", an alternative perft given by Steven Edwards',
  tallies: {},
  nodes: { 1: 46, 2: 2079, 3: 89890 },
};

export const PERFT_POSITIONS: readonly PerftPosition[] = [
  INITIAL_POSITION,
  KIWIPETE,
  POSITION_3,
  POSITION_4,
  POSITION_4_MIRRORED,
  POSITION_5,
  POSITION_6,
];
