// Dev page (/gpu-pmcts.html): PMCTS with every step on the GPU and T1 through ONNX Runtime on the same device, against
// ParticleMcts (CPU, float64) with the app's CPU-fed evaluator; reports tree agreement, the chosen moves and timings

import * as ort from 'onnxruntime-web';

import type { GpuBufferLike, GpuDeviceLike } from '../src/gpu/device.js';
import { GpuChessRules } from '../src/gpu/chess/rules.js';
import { GpuPmctsKernels } from '../src/gpu/pmcts/kernels.js';
import { GpuPmcts, type GpuPmctsNetwork } from '../src/gpu/pmcts/search.js';
import { ChessState, Lc0Evaluator, createOrtNetwork } from '../src/index.js';
import { ParticleMcts, type PmctsNodeView } from '../src/pmcts/particle.js';
import { absoluteModelUrl, loadManifest } from './models';

const ITERATIONS = 8;
const out = document.getElementById('out')!;
const log = (line: string): void => {
  out.textContent += `\n${line}`;
};

// T1 reading our planes buffer in place; its outputs stay on the GPU until the next call releases them
function ortNetwork(session: ort.InferenceSession): GpuPmctsNetwork {
  const input = session.inputNames[0]!;
  const policyName = session.outputNames.find((n) => n.includes('policy'))!;
  const wdlName = session.outputNames.find((n) => n.includes('wdl'))!;
  let previous: ort.InferenceSession.ReturnType | null = null;
  return {
    async run(planes: GpuBufferLike, batch: number) {
      for (const tensor of Object.values(previous ?? {})) tensor.dispose();
      const tensor = ort.Tensor.fromGpuBuffer(planes as unknown as ort.Tensor.GpuBufferType, { dataType: 'float32', dims: [batch, 112, 8, 8] });
      previous = await session.run({ [input]: tensor });
      return {
        policy: previous[policyName]!.gpuBuffer as unknown as GpuBufferLike,
        wdl: previous[wdlName]!.gpuBuffer as unknown as GpuBufferLike,
      };
    },
    dispose() {
      for (const tensor of Object.values(previous ?? {})) tensor.dispose();
    },
  };
}

function sameTree(cpu: readonly PmctsNodeView[], gpu: readonly PmctsNodeView[]): string {
  if (cpu.length !== gpu.length) return `different sizes (${gpu.length} vs ${cpu.length} nodes)`;
  let worstV = 0;
  for (let i = 0; i < cpu.length; i++) {
    const c = cpu[i]!;
    const g = gpu[i]!;
    if (c.parent !== g.parent || c.action !== g.action || c.kind !== g.kind || c.children.join() !== g.children.join()) return `structure differs at node ${i}`;
    worstV = Math.max(worstV, Math.abs(c.v - g.v));
  }
  return `identical structure, ${cpu.length} nodes, max |Δv| ${worstV.toExponential(1)}`;
}

async function main(): Promise<boolean> {
  const [model] = await loadManifest();
  const bytes = new Uint8Array(await (await fetch(absoluteModelUrl(model!))).arrayBuffer());
  const gpuSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer' });
  const cpuFedSession = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
  const device = (await ort.env.webgpu.device) as unknown as GpuDeviceLike;
  const kernels = await GpuPmctsKernels.create(await GpuChessRules.create(device));
  const network = ortNetwork(gpuSession);
  const evaluator = new Lc0Evaluator(createOrtNetwork(cpuFedSession, ort.Tensor));

  const roots: [string, () => ChessState][] = [
    ['start', () => ChessState.initial()],
    ['Ruy Lopez, after 4…Nxe4', () => ChessState.fromSnapshot({ startFen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', moves: ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'g8f6', 'e1g1', 'f6e4'] })],
  ];
  let ok = true;
  for (const [name, root] of roots) {
    for (const particles of [16, 64]) {
      const options = { particles, iterations: ITERATIONS, seed: 565, maxDepth: 64 };
      // One untimed iteration each warms the network for this batch shape
      const warmCpu = await ParticleMcts.create(root(), evaluator, options);
      await warmCpu.runIteration();
      const warmGpu = await GpuPmcts.create(kernels, root(), network, options);
      await warmGpu.runIteration();
      warmGpu.dispose();

      let start = performance.now();
      const cpu = await ParticleMcts.create(root(), evaluator, options);
      for (let i = 0; i < ITERATIONS; i++) await cpu.runIteration();
      const cpuMs = performance.now() - start;

      start = performance.now();
      const gpu = await GpuPmcts.create(kernels, root(), network, options);
      await gpu.run();
      const gpuOutput = await gpu.rootOutput();
      const gpuMs = performance.now() - start;

      const agreement = sameTree(cpu.describe(), await gpu.describe());
      const cpuMove = cpu.rootOutput().move;
      ok &&= agreement.startsWith('identical') && cpuMove === gpuOutput.move;
      log(`${name}, N = ${particles}: ${agreement}; move CPU ${cpuMove}, GPU ${gpuOutput.move}; ${ITERATIONS} iterations CPU ${cpuMs.toFixed(0)} ms, GPU ${gpuMs.toFixed(0)} ms`);
      gpu.dispose();
    }
  }
  network.dispose?.();
  return ok;
}

main().then(
  (ok) => {
    document.title = ok ? 'PASS' : 'FAIL';
  },
  (error: unknown) => {
    log(`error: ${error instanceof Error ? `${error.message}\n${error.stack}` : String(error)}`);
    document.title = 'ERROR';
  },
);
