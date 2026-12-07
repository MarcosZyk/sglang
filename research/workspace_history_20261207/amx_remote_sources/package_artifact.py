"""Create a scoped, hashed research archive inside Docker.

Call final_audit.py after final source/document edits, then call this script.
Only enumerated artifact directories and required dependencies are packaged.
"""
from pathlib import Path
import datetime
import gzip
import hashlib
import io
import json
import tarfile

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
report = root / 'reports/kda_system'
audit = json.loads((report / 'final_audit.json').read_text())
assert audit['complete']
records = {}
def add(path, arcname=None):
    assert path.is_file() and not path.is_symlink(), str(path)
    name = arcname or str(path.relative_to(root))
    rel = Path(name)
    assert not rel.is_absolute() and '..' not in rel.parts
    assert not any(part in {'.env', '.git', '.cache', '__pycache__', 'core'} for part in rel.parts)
    assert name not in records
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    records[name] = {'source': path, 'path': name, 'bytes': path.stat().st_size, 'sha256': h}

excluded_programs = {'layout_draft.py', 'publication_figures.py', 'upgrade_canonical.py',
                     'add_stronger_controls.py', 'coalesce_downloads.py', 'correct_attribution.py'}
for path in sorted((root / 'research/kda_system').iterdir()):
    if path.is_file() and path.name not in excluded_programs:
        add(path)
add(root / 'research/kda_system/ARTIFACT_README.md', 'README.md')
for rel in ['AGENTS.md', 'research/build_kda_cpu_poc.py', 'research/prototypes/kda_cpu_poc.cpp',
            'reports/kda_amx/2026-11-03/build.json']:
    add(root / rel)
for path in sorted((root / 'paper').rglob('*')):
    if path.is_file() and path.suffix in {'.tex', '.bib', '.sty', '.bst', '.pdf', '.png', '.svg'} and not path.name.startswith('example_paper'):
        add(path)
asset_exclusions = {'weight_index.txt', 'tiktoken.model', 'tokenizer_config.json',
                    'encoding_k3.py', 'tokenization_kimi.py', 'kimi_k3_processor.py'}
for path in sorted(report.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or 'pdf_review' in path.parts:
        continue
    if 'architecture_review' in path.parts and path.suffix in {'.pdf', '.html'}:
        continue  # Keep citations, text excerpts and receipts; reference PDFs remain in workspace.
    if path.name in asset_exclusions or path.name in {'package_receipt.json', 'manuscript_text.txt'}:
        continue
    if path.suffix in {'.tar', '.gz', '.sha256'} or path.name.startswith(('reproduction_', 'amx_kda_icml_artifact.')):
        continue
    add(path)
prior = root / 'reports/kda_amx/2026-11-03'
for name in ['novelty_assessment.json', 'prior_sources.json', 'prior_discovery.json',
             'source_retry.json', 'targeted_source_check.json', 'independent_cpu_source_check.json']:
    add(prior / name)
for folder in ['sources', 'papers']:
    base = prior / folder
    if base.exists():
        for path in sorted(base.rglob('*')):
            if path.is_file() and path.suffix in {'.json', '.txt'}:
                add(path)
for rel in ['research/kda_amx_prior_sources.py', 'research/kda_amx_source_retry.py',
            'research/kda_targeted_source_check.py', 'research/kda_amx_independent_cpu_check.py']:
    add(root / rel)

# Every audited payload present here must still match its final workspace hash.
workspace_hashes = {x['path']: x['sha256'] for x in json.loads((report / 'artifact_hashes.json').read_text())['files']}
for name, row in records.items():
    if name in workspace_hashes:
        assert row['sha256'] == workspace_hashes[name], 'Run final_audit.py after the last edit: ' + name
manifest = {'complete': True, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'file_count': len(records),
            'scope': 'Paper, implemented kernels, reproducibility code, raw results, selected-asset provenance, literature receipts and licenses; excludes trained weights/traces and compiled extensions',
            'files': [{k: v for k, v in row.items() if k != 'source'} for _, row in sorted(records.items())]}
raw_manifest = (json.dumps(manifest, indent=2) + '\n').encode()
archive = report / 'amx_kda_icml_artifact.tar.gz'
partial = archive.with_suffix('.partial')
with partial.open('wb') as raw:
    with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as tar:
            for name, row in sorted(records.items()):
                data = row['source'].read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
            info = tarfile.TarInfo('PACKAGE_MANIFEST.json')
            info.size = len(raw_manifest)
            info.mode = 0o644
            info.mtime = 0
            tar.addfile(info, io.BytesIO(raw_manifest))
partial.replace(archive)
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
(report / 'amx_kda_icml_artifact.tar.gz.sha256').write_text(digest + '  ' + archive.name + '\n')
receipt = {'complete': True, 'path': str(archive.relative_to(root)), 'bytes': archive.stat().st_size,
           'sha256': digest, 'files': len(records), 'payload_bytes': sum(x['bytes'] for x in records.values()),
           'package_manifest_sha256': hashlib.sha256(raw_manifest).hexdigest(), 'scope': manifest['scope']}
(report / 'package_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
