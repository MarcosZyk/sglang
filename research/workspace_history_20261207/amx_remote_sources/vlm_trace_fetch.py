"""Fetch the pinned public ServeGen multimodal release inside Docker.

Store upstream bytes and Git blob receipts, including bounded network retries.
No raw prompts or real individual requests are supplied by this release.
"""
from pathlib import Path
import concurrent.futures, datetime, hashlib, json, time, urllib.request
assert Path('/.dockerenv').exists()
ROOT = Path('/workspace')
REPORT = ROOT / 'reports/vlm_production_traces'
TREE = json.loads((REPORT / 'servegen_tree.json').read_text())
REV = TREE['sha']
DEST = ROOT / '.cache/vlm_production_traces/ServeGen'
PREFIX = 'data/multimodal/mm-image/'
selected = [x for x in TREE['tree'] if x['type'] == 'blob' and
            (x['path'].startswith(PREFIX) or x['path'].startswith('servegen/') or
             x['path'] in ['LICENSE', 'LICENSE.txt', 'README.md', 'setup.py', 'pyproject.toml', 'requirements.txt'])]

def fetch(item):
    rel = item['path']; path = DEST / rel; path.parent.mkdir(parents=True, exist_ok=True)
    rec = {'path': rel, 'git_blob': item['sha'], 'revision': REV, 'attempts': []}
    def verify(data):
        blob = b'blob ' + str(len(data)).encode() + b'\0' + data
        assert hashlib.sha1(blob).hexdigest() == item['sha'], rel
        return hashlib.sha256(data).hexdigest()
    if path.exists():
        try:
            rec.update(complete=True, sha256=verify(path.read_bytes()), cached=True)
            return rec
        except AssertionError:
            pass
    urls = ['https://raw.githubusercontent.com/alibaba/ServeGen/' + REV + '/' + rel,
            'https://api.github.com/repos/alibaba/ServeGen/contents/' + rel + '?ref=' + REV]
    for url in urls:
        for attempt in range(2):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AMX-Research/1.0'}), timeout=15) as response:
                    data = response.read(); final = response.geturl()
                if '/contents/' in url:
                    import base64
                    data = base64.b64decode(json.loads(data)['content'])
                sha = verify(data); path.write_bytes(data)
                rec.update(complete=True, sha256=sha, final_url=final, bytes=len(data))
                print('FETCHED', rel, len(data), flush=True)
                return rec
            except Exception as error:
                rec['attempts'].append({'url': url, 'attempt': attempt + 1, 'error': str(error)})
                time.sleep(0.5)
    rec['complete'] = False
    print('FAILED', rel, rec['attempts'][-1], flush=True)
    return rec

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    records = list(pool.map(fetch, selected))
receipt = dict(complete=all(x['complete'] for x in records), revision=REV,
               retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               destination=str(DEST.relative_to(ROOT)), records=records,
               scope='Public production-derived per-client field distributions and fitted arrivals, not original request payloads or original per-request joint trace')
(REPORT / 'servegen_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print('SERVEGEN FETCH COMPLETE', receipt['complete'], len(records), flush=True)
assert receipt['complete']
