import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, copyFileSync, renameSync, createReadStream, statSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(readFileSync(resolve(root,'scripts/model-manifest.json')));
function run(command, args, cwd = root) {
  const result = spawnSync(command,args,{ cwd,stdio:'inherit' });
  if (result.status !== 0) throw new Error(`${command} failed: ${result.error?.message || result.status}`);
}
async function verify(path, artifact) {
  if (!existsSync(path) || statSync(path).size !== artifact.size) return false;
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex') === artifact.sha256;
}
try {
  if (process.platform === 'darwin' && spawnSync('which',['llama-server']).status !== 0) run('brew',['install','llama.cpp']);
  else if (spawnSync('which',['llama-server']).status !== 0) throw new Error('Install llama.cpp and put llama-server on PATH before setup.');
  for (const app of ['backend','frontend']) {
    run('npm',['ci'],resolve(root,`apps/${app}`));
    const env = resolve(root,`apps/${app}/.env`);
    if (!existsSync(env)) copyFileSync(`${env}.example`,env);
  }
  const directory = resolve(root,'models/qwen3-vl-2b'); mkdirSync(directory,{ recursive:true });
  for (const artifact of manifest.files) {
    const target = resolve(directory,artifact.name);
    if (await verify(target,artifact)) { console.log(`Verified ${artifact.name}`); continue; }
    if (existsSync(target)) throw new Error(`Checksum mismatch: ${target}. Move this file aside and run setup again.`);
    const partial = `${target}.part`;
    if (!(await verify(partial,artifact))) run('curl',['-fL','--retry','3','--continue-at','-','--output',partial,`https://huggingface.co/${manifest.repository}/resolve/${manifest.revision}/${artifact.name}`]);
    if (!(await verify(partial,artifact))) throw new Error(`Checksum mismatch: ${partial}. Move this file aside before retrying.`);
    renameSync(partial,target);
    console.log(`Verified ${artifact.name}`);
  }
  console.log('Setup complete. MongoDB must be installed (an existing local service can be reused). Run npm run dev:up.');
} catch (error) { console.error(error.message); process.exitCode = 1; }
