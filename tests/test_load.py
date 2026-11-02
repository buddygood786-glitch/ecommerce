"""Verify pinned model artifacts and a platform-appropriate inference runtime."""
import hashlib
import json
import shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
manifest = json.loads((ROOT / 'scripts/model-manifest.json').read_text())
runtime = shutil.which('llama-server') or shutil.which('llama-server.exe')
if not runtime and (ROOT / 'runtime/llama.cpp/llama-server.exe').is_file():
    runtime = str(ROOT / 'runtime/llama.cpp/llama-server.exe')
if not runtime:
    raise SystemExit('Missing llama-server. Install llama.cpp and run npm run setup.')
print(f'OK runtime: {runtime}')
for artifact in manifest['files']:
    path = ROOT / 'models/qwen3-vl-2b' / artifact['name']
    if not path.is_file():
        raise SystemExit(f'Missing model artifact: {path}. Run npm run setup.')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != artifact['sha256']:
        raise SystemExit(f'Checksum mismatch: {path}')
    print(f'OK SHA-256: {artifact["name"]}')
