export type SideChoice = 'w' | 'b' | 'random';

export interface GameSettings {
  readonly engineId: string;
  readonly side: SideChoice;
  readonly nodes: number;
}

export const NODES_MIN = 1;
export const NODES_MAX = 800;
export const DEFAULT_SETTINGS: GameSettings = { engineId: 'stub:random', side: 'w', nodes: 100 };

const STORAGE_KEY = 'pcz.settings.v1';

export function sanitizeSettings(value: unknown): GameSettings {
  if (typeof value !== 'object' || value === null) return DEFAULT_SETTINGS;
  const raw = value as Record<string, unknown>;
  const engineId = typeof raw['engineId'] === 'string' ? raw['engineId'] : DEFAULT_SETTINGS.engineId;
  const side = raw['side'] === 'w' || raw['side'] === 'b' || raw['side'] === 'random' ? raw['side'] : DEFAULT_SETTINGS.side;
  const nodes =
    typeof raw['nodes'] === 'number' && Number.isFinite(raw['nodes'])
      ? Math.min(NODES_MAX, Math.max(NODES_MIN, Math.round(raw['nodes'])))
      : DEFAULT_SETTINGS.nodes;
  return { engineId, side, nodes };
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
