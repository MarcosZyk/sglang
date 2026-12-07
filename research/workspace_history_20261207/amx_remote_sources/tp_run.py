"""Sequential single-host TP trials; original experiment files are untouched."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
assert Path('/.dockerenv').exists()
root = Path('/workspace')
r = root / 'reports/kda_system/tp'
r.mkdir(exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument('--pilot', action='store_true')
p.add_argument('--collect-source', action='store_true')
args = p.parse_args()
if args.collect_source:
    import importlib.util
    base = Path(importlib.util.find_spec('sglang').origin).parent
    files = {}
    for relative in ['srt/models/kimi_k3.py', 'srt/layers/linear.py', 'srt/layers/attention/linear/kernels/kda_triton.py']:
        source = base / relative
        target = r / ('sglang_' + relative.replace('/', '__') + '.txt')
        target.write_text(source.read_text())
        files[relative] = {'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                           'copy': str(target.relative_to(root))}
    (r / 'source_review.json').write_text(json.dumps({'complete': True, 'files': files,
        'sglang_version': '0.5.22', 'scope': 'Operational source: head sharding, row output projection and stage-boundary sum; source inspection only.'}, indent=2)+'\n')
    raise SystemExit(0)
# One fixed aggregate budget, plus a fixed per-rank lane. On one node the latter
# increases allocated cores, not independent memory controllers or node count.
configs = [(1, 16), (2, 16), (4, 16), (8, 8), (1, 64), (2, 32)]
if args.pilot:
    configs = [(2, 16)]
commands = []
for world, threads in configs:
    for rep in range(1 if args.pilot else 3):
        for isa in (['default'] if args.pilot else ['default', 'avx512']):
            output = r / (('pilot_' if args.pilot else '') + f'tp{world}_t{threads}_{isa}_r{rep}.json')
            cmd = ['torchrun', '--standalone', '--nnodes=1', f'--nproc-per-node={world}',
                   'research/kda_system/tp_worker.py', '--threads', str(threads),
                   '--rep', str(rep), '--isa', isa, '--output', str(output)]
            commands.append({'world': world, 'threads': threads, 'rep': rep, 'isa': isa,
                             'output': str(output.relative_to(root)), 'command': cmd})
worker_sha = hashlib.sha256((root/'research/kda_system/tp_worker.py').read_bytes()).hexdigest()
plan = {'complete': True, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'configs': configs, 'replicates': 1 if args.pilot else 3, 'windows_per_variant': 7,
        'worker_source_sha256': worker_sha, 'commands': commands,
        'scope': 'Single-host loopback Gloo head TP; fixed total64 and fixed16-per-rank probes. No multi-node SLO.'}
(r / ('pilot_plan.json' if args.pilot else 'plan.json')).write_text(json.dumps(plan, indent=2)+'\n')
manifest_path = r / ('pilot_manifest.json' if args.pilot else 'manifest.json')
manifest = {'complete': False, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'worker_source_sha256': worker_sha, 'runs': []}
for row in commands:
    env = os.environ.copy()
    for key in ['ONEDNN_MAX_CPU_ISA', 'DNNL_MAX_CPU_ISA']:
        env.pop(key, None)
    if row['isa'] == 'avx512':
        env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16', DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
    env.update(OMP_NUM_THREADS=str(row['threads']), GLOO_SOCKET_IFNAME='lo',
               SGLANG_USE_CPU_ENGINE='1', PYTHONUNBUFFERED='1')
    log = root / Path(row['output']).with_suffix('.log')
    print('TP RUN', row['world'], row['threads'], row['isa'], row['rep'], flush=True)
    with log.open('w') as stream:
        code = subprocess.call(row['command'], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    manifest['runs'].append({**row, 'code': code, 'log': str(log.relative_to(root))})
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    assert code == 0, f'Failed TP trial; inspect {log}'
    result = json.loads((root/row['output']).read_text())
    assert result['complete'] and result['worker_source_sha256'] == worker_sha
manifest['complete'] = True
manifest['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
print('TP TRIAL GROUPS COMPLETE', len(commands), flush=True)
