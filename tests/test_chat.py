"""Send a text/image smoke test to the running local model server."""
import argparse
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompt', nargs='?', default='Reply with exactly one word: OK')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--max-tokens', type=int, default=128)
    args = parser.parse_args()
    content = args.prompt
    if args.image:
        mime = mimetypes.guess_type(args.image.name)[0]
        if mime not in {'image/jpeg', 'image/png', 'image/webp'} or not args.image.is_file():
            raise SystemExit('Use an existing JPEG, PNG, or WebP file')
        image = base64.b64encode(args.image.read_bytes()).decode()
        content = [{'type':'text','text':args.prompt}, {'type':'image_url','image_url':{'url':f'data:{mime};base64,{image}'}}]
    payload = {'temperature':0,'max_tokens':args.max_tokens,'messages':[{'role':'user','content':content}]}
    url = os.environ.get('MODEL_BASE_URL','http://127.0.0.1:8080') + '/v1/chat/completions'
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            print(json.load(response)['choices'][0]['message']['content'])
    except (urllib.error.URLError, TimeoutError) as error:
        raise SystemExit(f'Local model request failed. Run npm run dev:up first. {error}')
if __name__ == '__main__':
    main()
