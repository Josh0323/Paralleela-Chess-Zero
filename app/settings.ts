import type { Device, SearchMode } from './models';

// 'engine' makes the engine play both sides, one move per click; 'analysis' lets the human move both sides while the engine evaluates
export type SideChoice = 'w' | 'b' | 'random' | 'engine' | 'analysis';

export interface GameSettings {
  readonly engineId: string;
  readonly side: SideChoice;
  readonly nodes: number;
  readonly device: Device;
  readonly search: SearchMode;
}

export const NODES_MIN = 1;
export const NODES_MAX = 10_000;
// An empty engineId means the first model in models.json
export const DEFAULT_SETTINGS: GameSettings = { engineId: '', side: 'w', nodes: 100, device: 'cpu', search: 'tree' };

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
  const device = raw['device'] === 'cpu' || raw['device'] === 'gpu' ? raw['device'] : DEFAULT_SETTINGS.device;
  const search =
    raw['search'] === 'tree' || raw['search'] === 'batched' || raw['search'] === 'gpu-batched' || raw['search'] === 'pmcts' || raw['search'] === 'policy'
      ? raw['search']
      : DEFAULT_SETTINGS.search;
  return { engineId, side, nodes, device, search };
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
