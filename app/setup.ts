import type { ModelEntry } from '../src/engine/contract.js';
import { el } from './dom';
import { clearModelCache, isModelCached } from './engine/model-cache';
import { log } from './log';
import { absoluteModelUrl, availableStubs, loadManifest, resolveEngine, type Device, type EngineChoice } from './models';
import { NODES_MAX, NODES_MIN, loadSettings, saveSettings, type GameSettings, type SideChoice } from './settings';

export interface StartRequest {
  readonly settings: GameSettings;
  readonly engine: EngineChoice;
}

const DEVICES: readonly [Device, string][] = [
  ['cpu', 'CPU (WebAssembly)'],
  ['gpu', 'GPU (WebGPU)'],
];
const HAS_WEBGPU = 'gpu' in navigator;

const SIDES: readonly [SideChoice, string][] = [
  ['w', 'White'],
  ['b', 'Black'],
  ['random', 'Random'],
  ['engine', 'Engine vs engine'],
];

export function renderSetup(root: HTMLElement, onStart: (request: StartRequest) => void): void {
  let settings = loadSettings();
  if (!HAS_WEBGPU) settings = { ...settings, device: 'cpu' };
  let models: readonly ModelEntry[] = [];
  let cachedIds = new Set<string>();

  const engineList = el('div', { class: 'choices' });
  const modelStatus = el('div', { class: 'muted' });
  const clearCacheButton = el('button', { type: 'button', hidden: true }, 'Clear cached models');
  clearCacheButton.addEventListener('click', () => {
    void clearModelCache().then(() => {
      log('Cleared cached models');
      return refreshCached();
    });
  });
  const nodesInput = el('input', {
    id: 'nodes',
    name: 'nodes',
    type: 'range',
    min: String(NODES_MIN),
    max: String(NODES_MAX),
    step: '1',
    value: String(settings.nodes),
  });
  const nodesValue = el('output', { for: 'nodes' }, String(settings.nodes));
  const deviceRadios = DEVICES.map(([value, label]) =>
    el(
      'label',
      {},
      el('input', { type: 'radio', name: 'device', value, checked: settings.device === value, disabled: value === 'gpu' && !HAS_WEBGPU }),
      label,
    ),
  );
  const sideRadios = SIDES.map(([value, label]) =>
    el('label', {}, el('input', { type: 'radio', name: 'side', value, checked: settings.side === value }), label),
  );

  const form = el(
    'form',
    { class: 'setup' },
    el('h1', {}, 'Paralleela Chess Zero'),
    el('fieldset', {}, el('legend', {}, 'Engine'), engineList, modelStatus, clearCacheButton),
    el(
      'fieldset',
      {},
      el('legend', {}, 'Network runs on'),
      el('div', { class: 'choices row' }, ...deviceRadios),
      el('p', { class: 'muted' }, HAS_WEBGPU ? 'Models only; stubs have no network' : 'WebGPU is not available in this browser'),
    ),
    el('fieldset', {}, el('legend', {}, 'Play as'), el('div', { class: 'choices row' }, ...sideRadios)),
    el(
      'fieldset',
      {},
      el('legend', {}, 'Nodes per move'),
      el('div', { class: 'row' }, nodesInput, nodesValue),
      el('p', { class: 'muted' }, '1 = policy only, no search'),
    ),
    el('button', { type: 'submit' }, 'Start game'),
  );
  root.replaceChildren(form);

  function renderEngines(): void {
    const options: [string, string][] = [
      ...availableStubs().map((stub): [string, string] => [`stub:${stub.id}`, stub.label]),
      ...models.map((model): [string, string] => [
        `model:${model.id}`,
        `${model.name} · ${formatMegabytes(model.bytes)}${cachedIds.has(model.id) ? ' · cached' : ''}`,
      ]),
    ];
    clearCacheButton.hidden = models.length === 0;
    const checked = options.some(([id]) => id === settings.engineId) ? settings.engineId : options[0]![0];
    engineList.replaceChildren(
      ...options.map(([id, label]) =>
        el('label', {}, el('input', { type: 'radio', name: 'engine', value: id, checked: id === checked }), label),
      ),
    );
  }

  async function refreshModels(): Promise<void> {
    modelStatus.replaceChildren('Loading models.json…');
    try {
      models = await loadManifest();
      modelStatus.replaceChildren(models.length === 0 ? 'No models listed in models.json yet.' : '');
    } catch (error) {
      models = [];
      const message = error instanceof Error ? error.message : String(error);
      log(`Could not load models: ${message}`, 'error');
      const retry = el('button', { type: 'button' }, 'Retry');
      retry.addEventListener('click', () => void refreshModels());
      modelStatus.replaceChildren(el('span', { class: 'error' }, `Could not load models: ${message} `), retry);
    }
    renderEngines();
    await refreshCached();
  }

  async function refreshCached(): Promise<void> {
    const flags = await Promise.all(models.map((model) => isModelCached(absoluteModelUrl(model))));
    cachedIds = new Set(models.filter((_, i) => flags[i]).map((model) => model.id));
    renderEngines();
  }

  function readForm(): GameSettings {
    const data = new FormData(form);
    return {
      engineId: String(data.get('engine') ?? settings.engineId),
      side: (data.get('side') as SideChoice | null) ?? settings.side,
      nodes: Number(data.get('nodes')),
      device: (data.get('device') as Device | null) ?? settings.device,
    };
  }

  nodesInput.addEventListener('input', () => {
    nodesValue.textContent = nodesInput.value;
  });
  form.addEventListener('change', () => {
    settings = readForm();
    saveSettings(settings);
  });
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    settings = readForm();
    const engine = resolveEngine(settings.engineId, models, settings.device);
    if (!engine) {
      log(`Unknown engine ${settings.engineId}`, 'error');
      return;
    }
    saveSettings(settings);
    onStart({ settings, engine });
  });

  renderEngines();
  void refreshModels();
}

function formatMegabytes(bytes: number): string {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}
