import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { spawn, execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync, openSync, closeSync, copyFileSync, unlinkSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseEnv } from 'node:util';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const run = resolve(root, '.run');
mkdirSync(run, { recursive: true });
const stateFile = resolve(run, 'processes.json');
const state = existsSync(stateFile) ? JSON.parse(readFileSync(stateFile)) : {};
const save = () => writeFileSync(stateFile, JSON.stringify(state, null, 2));
const envFile = resolve(root, 'apps/backend/.env');
if (!existsSync(envFile)) copyFileSync(`${envFile}.example`, envFile);
const env = { ...process.env, ...parseEnv(readFileSync(envFile, 'utf8')) };
const apiURL = `http://127.0.0.1:${env.PORT || 3000}`;
const modelURL = env.MODEL_BASE_URL || 'http://127.0.0.1:8080';
const reviewModelURL = env.REVIEW_MODEL_BASE_URL || 'http://127.0.0.1:8082';
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
function owned(info) {
  try {
    if (process.platform === 'win32') return execFileSync('wmic', ['process','where',`ProcessId=${info.pid}`,'get','CommandLine'], { encoding: 'utf8' }).includes(info.marker);
    return execFileSync('ps', ['-p', String(info.pid), '-o', 'command='], { encoding: 'utf8' }).includes(info.marker);
  } catch { return false; }
}
async function json(url, headers) { try { const response = await fetch(url, { headers, signal: AbortSignal.timeout(1500) }); return response.ok ? await response.json() : null; } catch { return null; } }
async function alive(url) { try { return (await fetch(url, { signal: AbortSignal.timeout(1500) })).ok; } catch { return false; } }
// /api/health requires the session cookie whenever APP_PASSWORD is set (the
// frontend relies on an unauthenticated health check failing with 401 to
// know it's logged out), so this script must log in first to poll it itself.
async function authHeaders() {
  if (!env.APP_PASSWORD) return undefined;
  try {
    const response = await fetch(`${apiURL}/api/login`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password: env.APP_PASSWORD }), signal: AbortSignal.timeout(1500) });
    const cookie = response.headers.get('set-cookie');
    return cookie ? { cookie: cookie.split(';')[0] } : undefined;
  } catch { return undefined; }
}
function start(name, command, args, cwd, marker) {
  if (state[name] && owned(state[name])) return;
  const fd = openSync(resolve(run, `${name}.log`), 'a');
  const child = spawn(command, args, { cwd, env, detached: true, stdio: ['ignore', fd, fd] });
  child.on('error', error => console.error(`${name}: ${error.message}`));
  closeSync(fd);
  child.unref();
  if (!child.pid) throw new Error(`Cannot start ${name}`);
  state[name] = { pid: child.pid, marker };
  save();
}
async function waitReady(name, check, max = 60) {
  for (let attempt = 0; attempt < max; attempt++) {
    if (await check()) return;
    if (state[name] && !owned(state[name])) throw new Error(`${name} stopped. Read .run/${name}.log`);
    await delay(1000);
  }
  throw new Error(`${name} did not become ready. Read .run/${name}.log`);
}
async function down() {
  for (const name of ['frontend','backend','model','review-model','mongodb']) {
    const info = state[name];
    if (info && owned(info)) {
      process.kill(info.pid, 'SIGTERM');
      for (let attempt = 0; attempt < 100 && owned(info); attempt++) await delay(100);
      if (owned(info)) throw new Error(`${name} is still stopping; run dev:down again shortly.`);
      console.log(`Stopped ${name}`);
    }
    delete state[name]; save();
  }
}
async function up() {
  const binary = env.LLAMA_SERVER || 'llama-server';
  const modelFile = resolve(root, env.MODEL_FILE || 'models/qwen3-vl-2b/Qwen3VL-2B-Instruct-Q4_K_M.gguf');
  const projector = resolve(root, env.MODEL_PROJECTOR || 'models/qwen3-vl-2b/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf');
  for (const path of [modelFile, projector, resolve(root,'apps/backend/node_modules'), resolve(root,'apps/frontend/node_modules')]) if (!existsSync(path)) throw new Error(`Missing ${path}. Run npm run setup.`);
  if (env.MODEL_STAGE === 'fine-tuned' && modelFile.endsWith('/qwen3-vl-2b/Qwen3VL-2B-Instruct-Q4_K_M.gguf')) throw new Error('Cannot label the base model as fine-tuned. Configure the actual merged GGUF file.');
  if (env.MODEL_STAGE === 'fine-tuned' && !/^[a-f0-9]{64}$/i.test(env.MODEL_SHA256 || '')) throw new Error('Fine-tuned models require MODEL_SHA256. Use scripts/configure-model.mjs.');
  if (env.MODEL_SHA256) {
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(modelFile)) hash.update(chunk);
    if (hash.digest('hex') !== env.MODEL_SHA256.toLowerCase()) throw new Error('Model checksum mismatch');
  }
  const { MongoClient } = await import('../apps/backend/node_modules/mongodb/lib/index.js');
  const probe = new MongoClient(env.MONGODB_URI || 'mongodb://127.0.0.1:27017', { serverSelectionTimeoutMS: 1500 });
  try { await probe.connect(); await probe.db().command({ ping: 1 }); console.log('Using existing MongoDB'); }
  catch {
    if (env.MONGODB_URI && env.MONGODB_URI !== 'mongodb://127.0.0.1:27017') throw new Error('Configured MongoDB is unavailable. Start that database first.');
    const dbpath = resolve(run, 'mongodb'); mkdirSync(dbpath, { recursive: true });
    start('mongodb', 'mongod', ['--dbpath', dbpath, '--bind_ip', '127.0.0.1', '--port','27017'], root, dbpath);
    await delay(2000);
  } finally { await probe.close(); }
  const existingModel = await json(`${modelURL}/v1/models`);
  if (existingModel && existingModel.data?.[0]?.id !== env.MODEL_NAME) throw new Error('A different model already uses MODEL_BASE_URL. Stop it or choose another port.');
  if (!existingModel) start('model', binary, ['--model',modelFile,'--mmproj',projector,'--alias',env.MODEL_NAME || 'promoterx-base','--host','127.0.0.1','--port',new URL(modelURL).port || '8080','--image-min-tokens','1024','--ctx-size','8192','--parallel','1','--threads','4','--n-gpu-layers','99'], root, modelFile);
  await waitReady('model', () => alive(`${modelURL}/health`), 180);
  // Optional: the review_summarization adapter is a separate GGUF, run on CPU
  // (not GPU) specifically so it doesn't contend with the main model for this
  // machine's limited VRAM. Not every checkout will have trained/converted
  // it, so skip quietly rather than failing the whole stack when it's absent.
  const reviewModelFile = resolve(root, env.REVIEW_MODEL_FILE || 'models/review-summarization-gguf/review-summarization-Q4_K_M.gguf');
  if (existsSync(reviewModelFile)) {
    const existingReviewModel = await json(`${reviewModelURL}/v1/models`);
    if (existingReviewModel && existingReviewModel.data?.[0]?.id !== (env.REVIEW_MODEL_NAME || 'promoterx-review-summarization')) throw new Error('A different model already uses REVIEW_MODEL_BASE_URL. Stop it or choose another port.');
    if (!existingReviewModel) start('review-model', binary, ['--model',reviewModelFile,'--alias',env.REVIEW_MODEL_NAME || 'promoterx-review-summarization','--host','127.0.0.1','--port',new URL(reviewModelURL).port || '8082','--ctx-size','4096','--parallel','1','--threads','4','--n-gpu-layers','0'], root, reviewModelFile);
    await waitReady('review-model', () => alive(`${reviewModelURL}/health`), 180);
  } else {
    console.log(`Review-summarization model not found at ${reviewModelFile} — skipping. That feature will report unavailable until it's trained and converted.`);
  }
  const backend = resolve(root,'apps/backend/src/server.js');
  let headers = await authHeaders();
  const existingAPI = await json(`${apiURL}/api/health`, headers);
  if (existingAPI && existingAPI.service !== 'promoterx') throw new Error('Another API uses the configured port. Change PORT first.');
  if (!existingAPI) start('backend',process.execPath,[backend],resolve(root,'apps/backend'),backend);
  await waitReady('backend', async () => {
    if (!headers) headers = await authHeaders();
    return (await json(`${apiURL}/api/health`, headers))?.ready;
  });
  const frontend = resolve(root,'apps/frontend/node_modules/vite/bin/vite.js');
  if (!state.frontend || !owned(state.frontend)) {
    if (await alive('http://127.0.0.1:5173')) throw new Error('Port 5173 is already used by another frontend.');
    start('frontend',process.execPath,[frontend,'--host','127.0.0.1','--port','5173','--strictPort'],resolve(root,'apps/frontend'),frontend);
  }
  await waitReady('frontend', () => alive('http://127.0.0.1:5173'));
  console.log('PromoterX is running: http://localhost:5173');
  console.log(`Model: ${env.MODEL_NAME} (${env.MODEL_STAGE}). Logs: .run/`);
}
try {
  const action = process.argv[2];
  if (action === 'up') await up();
  else if (action === 'down') await down();
  else if (action === 'status') console.log(JSON.stringify({ health: await json(`${apiURL}/api/health`), frontend: await alive('http://127.0.0.1:5173'), processes: Object.fromEntries(Object.entries(state).map(([name,info]) => [name,{ ...info,running: owned(info) }])) },null,2));
  else throw new Error('Use up, down, or status');
} catch (error) { console.error(error.message); process.exitCode = 1; }
