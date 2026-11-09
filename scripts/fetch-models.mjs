// Downloads the models listed in app/public/models.json into app/public/models/ and checks their sha256
// Each entry needs a "source" URL to download from; "url" is where the app serves it
// Usage: npm run fetch-models            (skips files that are already present and correct)
//        npm run fetch-models -- --force (downloads everything again)

import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const publicDir = resolve(dirname(fileURLToPath(import.meta.url)), '../app/public');
const modelsDir = join(publicDir, 'models') + sep;
const force = process.argv.includes('--force');
const { models } = JSON.parse(await readFile(join(publicDir, 'models.json'), 'utf8'));

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const fileHash = (path) => readFile(path).then(sha256, () => null);

let failures = 0;
for (const model of models) {
  try {
    if (/^https?:/.test(model.url)) {
      console.log(`${model.id}: served from ${model.url}, nothing to fetch`);
      continue;
    }
    const target = resolve(publicDir, model.url);
    if (!target.startsWith(modelsDir)) throw new Error('url must point inside app/public/models/');
    if (!force && (await fileHash(target)) === model.sha256) {
      console.log(`${model.id}: up to date`);
      continue;
    }
    if (!model.source) throw new Error('file is missing or outdated, and the entry has no "source" URL');

    console.log(`${model.id}: downloading ${model.source}`);
    const response = await fetch(model.source);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    const hash = sha256(bytes);
    if (hash !== model.sha256) throw new Error(`sha256 mismatch: got ${hash}, expected ${model.sha256}`);
    await mkdir(dirname(target), { recursive: true });
    await writeFile(target, bytes);
    console.log(`${model.id}: saved ${(bytes.length / 1e6).toFixed(1)} MB to ${target}`);
  } catch (error) {
    failures++;
    console.error(`${model.id}: ${error instanceof Error ? error.message : error}`);
  }
}
process.exitCode = failures > 0 ? 1 : 0;
