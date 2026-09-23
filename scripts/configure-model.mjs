import { createHash } from 'node:crypto';
import { createReadStream, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const value = flag => args[args.indexOf(flag) + 1];
try {
  if (!args.includes('--file') || !args.includes('--sha256')) throw new Error('Usage: node scripts/configure-model.mjs --file /path/to/merged.gguf --sha256 EXPECTED_SHA256');
  const file = resolve(value('--file'));
  const expected = value('--sha256').toLowerCase();
  if (!file.endsWith('.gguf') || !existsSync(file) || !/^[a-f0-9]{64}$/.test(expected)) throw new Error('Supply an existing GGUF and its expected SHA-256');
  const base = JSON.parse(readFileSync(resolve(root,'scripts/model-manifest.json'))).files[0];
  if (expected === base.sha256) throw new Error('This is the base model, not a fine-tuned artifact.');
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  if (hash.digest('hex') !== expected) throw new Error('Model checksum does not match');
  const path = resolve(root,'apps/backend/.env');
  let env = readFileSync(existsSync(path) ? path : `${path}.example`,'utf8');
  for (const [key, entry] of Object.entries({ MODEL_FILE:JSON.stringify(file),MODEL_NAME:'promoterx-copywriting',MODEL_STAGE:'fine-tuned',MODEL_SHA256:expected })) {
    const line = `${key}=${entry}`;
    env = new RegExp(`^${key}=.*$`,'m').test(env) ? env.replace(new RegExp(`^${key}=.*$`,'m'),line) : env + `\n${line}\n`;
  }
  writeFileSync(path,env);
  console.log('Verified and configured the supplied merged model. Restart with npm run dev:down then npm run dev:up. Run npm run test:live to validate it.');
} catch (error) { console.error(error.message); process.exitCode = 1; }
