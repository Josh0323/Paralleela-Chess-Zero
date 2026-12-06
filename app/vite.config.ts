import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Cross-origin isolation: enables SharedArrayBuffer, WASM threads, and finer performance.now()
// ONNX Runtime Web's .wasm files are bundled and served from this origin, so they load under these headers
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  root: fileURLToPath(new URL('.', import.meta.url)),
  base: process.env['BASE_PATH'] ?? '/',
  build: { outDir: '../dist-app', emptyOutDir: true, target: 'es2022' },
  worker: { format: 'es' },
  // Pre-bundling moves ORT out of node_modules and breaks its import.meta.url lookup of the .wasm files
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  server: { headers: isolation },
  preview: { headers: isolation },
});
