import type { Side } from '../src/index.js';
import type { PlayerKind } from './controller';
import type { Device, Game, SearchMode } from './models';

export interface PlayerSettings {
  readonly kind: PlayerKind;
  readonly engineId: string;
  readonly device: Device;
  /** Seconds the engine gets to think; the search's own node cap is an internal safety limit, not a user setting */
  readonly timeLimitSeconds: number;
  /**
   * Leaves gathered per network call in 'mcts' mode, each walked with virtual loss; 1 is serial PUCT. Ignored by 'pmcts'
   * 8, not 16: virtual loss spreads a batch of 16 over weak sibling lines, which can bury a low-prior tactic. On
   * 5rkb/R4p2/1q3Pp1/3Bp3/2pP4/2Pn4/3B4/5QK1 w (Bxf7+, prior 2%) batch 8 finds it from 400 nodes like serial search, batch 16 only
   * from 1600; batch 8 cost about 8% more time per node on an M2 with the custom kernels
   */
  readonly batchSize: number;
  readonly search: SearchMode;
  /** Plays this side's move on the board as soon as the engine finds one; off leaves it to be played manually */
  readonly autoPlay: boolean;
}

export type GameSettings = Readonly<Record<Side, PlayerSettings>>;

export const TIME_LIMIT_MIN = 1;
export const TIME_LIMIT_MAX = 600;
export const BATCH_SIZE_MIN = 1;
export const BATCH_SIZE_MAX = 256;

// An empty engineId means the first model in models.json
const DEFAULT_PLAYER: PlayerSettings = {
  kind: 'engine',
  engineId: '',
  device: 'cpu',
  timeLimitSeconds: 5,
  batchSize: 1,
  search: 'mcts',
  autoPlay: true,
};
export const DEFAULT_SETTINGS: GameSettings = {
  w: { ...DEFAULT_PLAYER, kind: 'human' },
  b: { ...DEFAULT_PLAYER, kind: 'engine' },
};

const storageKey = (game: Game) => `pcz.settings.${game}.v2`;

function sanitizePlayer(value: unknown, fallback: PlayerSettings): PlayerSettings {
  if (typeof value !== 'object' || value === null) return fallback;
  const raw = value as Record<string, unknown>;
  const kind = raw['kind'] === 'human' || raw['kind'] === 'engine' ? raw['kind'] : fallback.kind;
  const engineId = typeof raw['engineId'] === 'string' ? raw['engineId'] : fallback.engineId;
  const timeLimitSeconds =
    typeof raw['timeLimitSeconds'] === 'number' && Number.isFinite(raw['timeLimitSeconds'])
      ? Math.min(TIME_LIMIT_MAX, Math.max(TIME_LIMIT_MIN, Math.round(raw['timeLimitSeconds'])))
      : fallback.timeLimitSeconds;
  const batchSize =
    typeof raw['batchSize'] === 'number' && Number.isFinite(raw['batchSize'])
      ? Math.min(BATCH_SIZE_MAX, Math.max(BATCH_SIZE_MIN, Math.round(raw['batchSize'])))
      : fallback.batchSize;
  const device = raw['device'] === 'cpu' || raw['device'] === 'gpu' ? raw['device'] : fallback.device;
  const search = raw['search'] === 'mcts' || raw['search'] === 'pmcts' ? raw['search'] : fallback.search;
  const autoPlay = typeof raw['autoPlay'] === 'boolean' ? raw['autoPlay'] : fallback.autoPlay;
  return { kind, engineId, device, timeLimitSeconds, batchSize, search, autoPlay };
}

export function sanitizeSettings(value: unknown): GameSettings {
  if (typeof value !== 'object' || value === null) return DEFAULT_SETTINGS;
  const raw = value as Record<string, unknown>;
  return {
    w: sanitizePlayer(raw['w'], DEFAULT_SETTINGS.w),
    b: sanitizePlayer(raw['b'], DEFAULT_SETTINGS.b),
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
