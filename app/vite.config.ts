import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Cross-origin isolation: enables SharedArrayBuffer, WASM threads, and finer performance.now()
// TODO(Gordon): make sure ONNX Runtime Web's .wasm files load under these headers
// (serve them from this origin, or set ort.env.wasm.wasmPaths to a source that allows it)
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  root: fileURLToPath(new URL('.', import.meta.url)),
  build: { outDir: '../dist-app', emptyOutDir: true, target: 'es2022' },
  worker: { format: 'es' },
  server: { headers: isolation },
  preview: { headers: isolation },
});
