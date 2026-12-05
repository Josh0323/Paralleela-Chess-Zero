import type { Device, SearchMode } from './models';

// 'engine' makes the engine play both sides, one move per click; 'analysis' lets the human move both sides while the engine evaluates
export type SideChoice = 'w' | 'b' | 'random' | 'engine' | 'analysis';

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

export const NODES_MIN = 1;
export const NODES_MAX = 1_000_000;
export const TIME_LIMIT_MIN = 0;
export const TIME_LIMIT_MAX = 600;
export const BATCH_SIZE_MIN = 1;
export const BATCH_SIZE_MAX = 256;
// An empty engineId means the first model in models.json
export const DEFAULT_SETTINGS: GameSettings = { engineId: '', side: 'w', nodes: 100, timeLimitSeconds: 0, batchSize: 1, device: 'cpu', search: 'mcts' };

const STORAGE_KEY = 'pcz.settings.v1';

export function sanitizeSettings(value: unknown): GameSettings {
  if (typeof value !== 'object' || value === null) return DEFAULT_SETTINGS;
  const raw = value as Record<string, unknown>;
  const engineId = typeof raw['engineId'] === 'string' ? raw['engineId'] : DEFAULT_SETTINGS.engineId;
  const side = raw['side'] === 'w' || raw['side'] === 'b' || raw['side'] === 'random' || raw['side'] === 'engine' || raw['side'] === 'analysis' ? raw['side'] : DEFAULT_SETTINGS.side;
  const nodes =
    typeof raw['nodes'] === 'number' && Number.isFinite(raw['nodes'])
      ? Math.min(NODES_MAX, Math.max(NODES_MIN, Math.round(raw['nodes'])))
      : DEFAULT_SETTINGS.nodes;
  const timeLimitSeconds =
    typeof raw['timeLimitSeconds'] === 'number' && Number.isFinite(raw['timeLimitSeconds'])
      ? Math.min(TIME_LIMIT_MAX, Math.max(TIME_LIMIT_MIN, Math.round(raw['timeLimitSeconds'])))
      : DEFAULT_SETTINGS.timeLimitSeconds;
  const batchSize =
    typeof raw['batchSize'] === 'number' && Number.isFinite(raw['batchSize'])
      ? Math.min(BATCH_SIZE_MAX, Math.max(BATCH_SIZE_MIN, Math.round(raw['batchSize'])))
      : DEFAULT_SETTINGS.batchSize;
  const device = raw['device'] === 'cpu' || raw['device'] === 'gpu' ? raw['device'] : DEFAULT_SETTINGS.device;
  const search = raw['search'] === 'mcts' || raw['search'] === 'pmcts' ? raw['search'] : DEFAULT_SETTINGS.search;
  return { engineId, side, nodes, timeLimitSeconds, batchSize, device, search };
}

export function loadSettings(): GameSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw === null ? DEFAULT_SETTINGS : sanitizeSettings(JSON.parse(raw));
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(settings: GameSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Storage can be blocked (private mode, site settings); settings just won't persist
  }
}
