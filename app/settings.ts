import type { Side } from '../src/index.js';
import type { PlayerKind } from './controller';
import { DEVICES, type Device, type Game, type SearchMode } from './models';

export interface PlayerSettings {
  readonly kind: PlayerKind;
  readonly engineId: string;
  readonly device: Device;
  readonly timeLimitSeconds: number;
  /**
   * Leaves per network call in 'mcts' mode (1 is serial PUCT); ignored by 'pmcts'. Defaults to 8, not 16: at 16, virtual
   * loss can bury a low-prior tactic (Bxf7+ on 5rkb/R4p2/1q3Pp1/3Bp3/2pP4/2Pn4/3B4/5QK1 w needs 1600 nodes vs 400)
   */
  readonly batchSize: number;
  readonly search: SearchMode;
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

/** Keeps fallback's value for anything missing or invalid, and clamps numbers */
export function sanitizePlayer(value: unknown, fallback: PlayerSettings): PlayerSettings {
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
  const device = typeof raw['device'] === 'string' && Object.hasOwn(DEVICES, raw['device']) ? (raw['device'] as Device) : fallback.device;
  const search = raw['search'] === 'mcts' || raw['search'] === 'pmcts' ? raw['search'] : fallback.search;
  const autoPlay = typeof raw['autoPlay'] === 'boolean' ? raw['autoPlay'] : fallback.autoPlay;
  return { kind, engineId, device, timeLimitSeconds, batchSize, search, autoPlay };
}

function sanitizeSettings(value: unknown): GameSettings {
  if (typeof value !== 'object' || value === null) return DEFAULT_SETTINGS;
  const raw = value as Record<string, unknown>;
  return {
    w: sanitizePlayer(raw['w'], DEFAULT_SETTINGS.w),
    b: sanitizePlayer(raw['b'], DEFAULT_SETTINGS.b),
  };
}

// Without WebGPU, a setting saved on a browser that had it falls back to the CPU and its CPU tree
export function loadSettings(game: Game, hasWebGpu: boolean): GameSettings {
  const settings = readStored(game);
  if (hasWebGpu) return settings;
  return { w: { ...settings.w, device: 'cpu', search: 'mcts' }, b: { ...settings.b, device: 'cpu', search: 'mcts' } };
}

function readStored(game: Game): GameSettings {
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
