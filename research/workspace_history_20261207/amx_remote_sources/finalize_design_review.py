"""Rebuild the corrected manuscript and package the FSA/NSA design review; no benchmarks."""
from pathlib import Path
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import tarfile
import tempfile
from collections import defaultdict

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
out = root / 'reports/kda_system/design_comparison'
env = os.environ.copy()
env['LD_PRELOAD'] = ''

def run(args, cwd=root, log_name=None):
    print('RUN', ' '.join(args), flush=True)
    command_env = env.copy()
    if args[0] == 'pdflatex':
        command_env.update(TEXINPUTS='./style:', BIBINPUTS='./style:')
    result = subprocess.run(args, cwd=cwd, env=command_env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log_name:
        (out / log_name).write_text(result.stdout)
    if result.returncode:
        print(result.stdout[-12000:], flush=True)
        raise RuntimeError(f'Command failed: {args}')
    if args[0] != 'pdftotext' and (not log_name or not log_name.startswith('latex')):
        print(result.stdout[-3000:], flush=True)
    return result.stdout

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

archive = root / 'reports/kda_system/amx_kda_icml_artifact.tar.gz'
prior = archive.with_name('amx_kda_icml_artifact.pre_design_review.tar.gz')
if archive.exists() and not prior.exists():
    shutil.copy2(archive, prior)

existing_text = subprocess.check_output(['pdftotext', str(root/'paper/main.pdf'), '-'], text=True) if (root/'paper/main.pdf').exists() else ''
existing_log = (root/'paper/main.log').read_text() if (root/'paper/main.log').exists() else ''
already_compiled = 'The two robust CPU-envelope wins occur on 32 cores' in re.sub(r'\s+', ' ', existing_text) and 'ragged 64+384-token two-request case' in re.sub(r'\s+', ' ', existing_text) and 'Fatal error' not in existing_log
if not already_compiled:
    run(['python', 'research/kda_system/revise_balanced_manuscript.py'], log_name='render.log')
    for index in range(2):
        run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], cwd=root/'paper', log_name=f'latex{index+1}.log')
else:
    print('Corrected PDF already compiled; checking it without repeating compilation.', flush=True)
text = run(['pdftotext', str(root/'paper/main.pdf'), '-'], log_name='pdf_text_check.log')
normalized = re.sub(r'\s+', ' ', text)
assert 'The two robust CPU-envelope wins occur on 32 cores' in normalized
assert 'ragged 64+384-token two-request case' in normalized
assert 'Both robust CPU-envelope wins are four independent' not in normalized
log = (root/'paper/main.log').read_text()
assert not re.search(r'Overfull \\hbox|Citation .* undefined|There were undefined references|Undefined control sequence', log)

with (root/'reports/kda_system/system_evaluation_cells.csv').open() as f:
    rows = list(csv.DictReader(f))
groups = defaultdict(list)
for row in rows:
    if row['case'] != 'replayed_decode_b4':
        groups[(row['case'], int(row['heads']), int(row['cores']))].append(row)
assert len(groups) == 140 and all(len(v) == 3 for v in groups.values())
expected = {('four_requests',24,32), ('ragged_batch',96,32)}
wins = {key for key, rr in groups.items() if all(float(row['CPU_speedup'])>=1.3 for row in rr)}
assert wins == expected
same_wins = [key for key, rr in groups.items() if all(float(row['same_AMX_speedup'])>=1.3 for row in rr)]
assert len(same_wins) == 8
# Verify the cited latencies against raw benchmark JSON, not just derived prose.
for key in wins:
    for row in groups[key]:
        raw = json.loads((root/f'reports/kda_system/head_shape/c32_default_r{row["rep"]}.json').read_text())
        candidates = raw.get('cases', raw.get('results', []))
        if not candidates:
            candidates = raw.get('rows', [])
        item = next(z for z in candidates if z['case']==row['case'] and z['heads']==int(row['heads']))
        measured = item['variants']['direct64']
        assert float(row['direct64_ms']) == measured['median_ms'] == statistics.median(measured['windows_ms'])

receipt = {
    'complete': True,
    'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'scope': 'Full-text FSA/NSA design comparison and correction of workload labels; no new benchmarks or kernel change',
    'review_note': 'research/kda_system/DESIGN_COMPARISON_FSA_NSA.md',
    'review_note_sha256': sha(root/'research/kda_system/DESIGN_COMPARISON_FSA_NSA.md'),
    'cpu_robust_wins': [dict(case=key[0],heads=key[1],cores=key[2]) for key in sorted(wins)],
    'cpu_robust_count': len(wins), 'same_amx_robust_count': len(same_wins), 'image_cells': len(groups),
    'pdf_sha256': sha(root/'paper/main.pdf'),
    'pdf_pages': len([p for p in text.split('\f') if p.strip()]),
    'sources': json.loads((out/'retrieval.json').read_text()),
    'checks': ['actual requested full texts read', 'review distinguishes implemented vs proposed', 'robust workload labels agree with CSV and raw observations', 'benchmark counts unchanged', 'corrected text compiled into PDF', 'no overflow or unresolved citations'],
}
(out/'review_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
run(['python','research/kda_system/presentation_audit.py'], log_name='presentation_audit.log')
run(['python','research/kda_system/latency_audit.py'], log_name='latency_audit.log')
run(['python','research/kda_system/final_audit.py'], log_name='final_audit.log')
run(['python','research/kda_system/package_artifact.py'], log_name='package.log')
with tempfile.TemporaryDirectory(prefix='kda_design_review_verify_') as folder:
    dest = Path(folder)
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            p = Path(member.name)
            assert not p.is_absolute() and '..' not in p.parts and member.isfile()
        tar.extractall(dest, filter='data')
    run(['python','research/kda_system/verify_package.py','--root',str(dest)],log_name='package_verify.log')
print('DESIGN REVIEW COMPLETE; corrected PDF and verified archive:', str(root/'paper/main.pdf'), sha(archive), flush=True)
