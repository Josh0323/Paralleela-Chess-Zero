import { DEVICES, SEARCH_MODES, type Device, type Game, type SearchMode } from './models';

// 'engine' makes the engine play both sides, one move per click; 'analysis' lets the human move both sides while the engine evaluates
// The page names 'w' and 'b' after the game's sides
export const SIDES = { w: 'First', b: 'Second', random: 'Random', engine: 'Engine vs engine', analysis: 'Analysis (move both sides)' } as const;
type SideChoice = keyof typeof SIDES;

export interface GameSettings {
  readonly engineId: string;
  readonly side: SideChoice;
  /** A hard cap, not a target: the search also stops early at timeLimitMs, whichever comes first */
  readonly nodes: number;
  /** Seconds; 0 means no time limit, just the node cap */
  readonly timeLimitSeconds: number;
  /**
   * Leaves gathered per network call in 'mcts' mode, each walked with virtual loss; 1 is serial PUCT. Ignored by 'pmcts'
   * 8, not 16: virtual loss spreads a batch of 16 over weak sibling lines, which can bury a low-prior tactic. On
   * 5rkb/R4p2/1q3Pp1/3Bp3/2pP4/2Pn4/3B4/5QK1 w (Bxf7+, prior 2%) batch 8 finds it from 400 nodes like serial search, batch 16 only
   * from 1600; batch 8 cost about 8% more time per node on an M2 with the custom kernels
   */
  readonly batchSize: number;
  readonly device: Device;
  readonly search: SearchMode;
}

export const LIMITS = { nodes: { min: 1, max: 1_000_000 }, timeLimitSeconds: { min: 0, max: 600 }, batchSize: { min: 1, max: 256 } } as const;
export type NumberSetting = keyof typeof LIMITS;
// An empty engineId means the first model in models.json
export const DEFAULT_SETTINGS: GameSettings = { engineId: '', side: 'w', nodes: 100, timeLimitSeconds: 0, batchSize: 1, device: 'cpu', search: 'mcts' };

// Chess keeps the key from before there were other games
const storageKey = (game: Game) => (game === 'chess' ? 'pcz.settings.v1' : `pcz.settings.${game}.v1`);

export function sanitizeSettings(value: unknown): GameSettings {
  if (typeof value !== 'object' || value === null) return DEFAULT_SETTINGS;
  const raw = value as Record<string, unknown>;
  return {
    engineId: typeof raw['engineId'] === 'string' ? raw['engineId'] : DEFAULT_SETTINGS.engineId,
    side: oneOf(raw['side'], SIDES, DEFAULT_SETTINGS.side),
    nodes: clamp(raw, 'nodes'),
    timeLimitSeconds: clamp(raw, 'timeLimitSeconds'),
    batchSize: clamp(raw, 'batchSize'),
    device: oneOf(raw['device'], DEVICES, DEFAULT_SETTINGS.device),
    search: oneOf(raw['search'], SEARCH_MODES, DEFAULT_SETTINGS.search),
  };
}

export function loadSettings(game: Game): GameSettings {
  try {
    const raw = localStorage.getItem(storageKey(game));
    return raw === null ? DEFAULT_SETTINGS : sanitizeSettings(JSON.parse(raw));
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(game: Game, settings: GameSettings): void {
  try {
    localStorage.setItem(storageKey(game), JSON.stringify(settings));
  } catch {
    // Storage can be blocked (private mode, site settings); settings just won't persist
  }
}

function oneOf<T extends string>(value: unknown, options: Readonly<Record<T, string>>, fallback: T): T {
  return typeof value === 'string' && Object.hasOwn(options, value) ? (value as T) : fallback;
}

// Rounds into LIMITS; anything but a finite number gives the default
function clamp(raw: Readonly<Record<string, unknown>>, name: NumberSetting): number {
  const value = raw[name];
  const { min, max } = LIMITS[name];
  return typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, Math.round(value))) : DEFAULT_SETTINGS[name];
}
