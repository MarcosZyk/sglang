"""Run the frozen follow-up after the existing A3B and K3 timing campaigns."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time

assert Path('/.dockerenv').exists()
ROOT = Path('/workspace')
OUT = ROOT / 'reports/kda_system/experiment_followup_20261106'
GLOBAL = ROOT / 'reports/servegen_evaluation'
planpath = OUT / 'next_plan.json'
plan = json.loads(planpath.read_text())
plan_hash = hashlib.sha256(planpath.read_bytes()).hexdigest()
status = dict(complete=False, pid=os.getpid(), started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              active_stage='waiting_existing_campaigns', plan_sha256=plan_hash, finished_workers=[], active_worker=None)


def save():
    tmp = OUT / 'next_campaign.tmp'
    tmp.write_text(json.dumps(status, indent=2) + '\n')
    tmp.replace(OUT / 'next_campaign_status.json')


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def verify_frozen():
    assert hashlib.sha256(planpath.read_bytes()).hexdigest() == plan_hash, 'Frozen plan changed'
    for rel, expected in plan['artifact_sha256'].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    validation = read(OUT / 'next_validation.json')
    assert validation.get('complete')
    assert hashlib.sha256((ROOT / '.cache/torch_extensions/kda_next/kda_next.so').read_bytes()).hexdigest() == validation['binary_sha256']
    preflight = read(OUT / 'next_worker_preflight.json')
    assert preflight.get('complete') and preflight.get('preflight') and preflight.get('plan_sha256') == plan_hash, 'Matching worker preflight required'


def report():
    groups, receipts, configs = {}, [], set()
    for path in sorted(OUT.glob('next_c*_r*.json')):
        result = read(path)
        if not result.get('complete') or result.get('plan_sha256') != plan_hash:
            continue
        config = (result['cores'], result['rep'])
        assert config not in configs and config[0] in plan['cores'] and config[1] in plan['reps']
        assert not result['preflight']
        configs.add(config)
        receipts.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in result['rows']:
            counts = {v['calls_per_window'] for v in row['variants'].values()}
            assert counts == {row['matched_calls_per_window']}
            for name, value in row['variants'].items():
                if name == 'current':
                    continue
                baseline = row['variants']['current']['median_ms']
                candidate = value['median_ms']
                assert baseline > 0 and candidate > 0
                key = (result['cores'], row['case'], row['boundary'], name)
                groups.setdefault(key, []).append(dict(rep=result['rep'], baseline_ms=baseline,
                                                       candidate_ms=candidate, ratio=baseline / candidate))
    rows = []
    for (cores, case, boundary, variant), reps in sorted(groups.items()):
        rows.append(dict(cores=cores, case=case, boundary=boundary, variant=variant, replicates=reps,
                         median_ratio=statistics.median(z['ratio'] for z in reps),
                         ratio_range=[min(z['ratio'] for z in reps), max(z['ratio'] for z in reps)],
                         all_1_30=len(reps) == 3 and min(z['ratio'] for z in reps) >= 1.30,
                         three_processes=len(reps) == 3))
    expected = {(c, r) for c in plan['cores'] for r in plan['reps']}
    summary = dict(complete=configs == expected, plan_sha256=plan_hash, receipts=receipts, rows=rows, scope=plan['scope'])
    tmp = OUT / 'next_summary.tmp'
    tmp.write_text(json.dumps(summary, indent=2) + '\n')
    tmp.replace(OUT / 'next_summary.json')
    print('NEXT REPORT', len(receipts), 'workers', len(rows), 'comparison cells', flush=True)


save()
try:
    verify_frozen()
    # The original serving pipeline failed; permit an independently locked
    # kernel campaign under the explicitly refrozen protocol.
    while True:
        a3b = read(GLOBAL / 'a3b/summary.json')
        k3 = read(GLOBAL / 'pipeline_status.json')
        status['waiting_for'] = dict(a3b_complete=a3b.get('complete', False),
                                     k3_campaign_complete=k3.get('k3_campaign_complete', False),
                                     k3_stage=k3.get('active_stage'), k3_error=k3.get('error'))
        status['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
        if plan.get('independent_after_prior_failure'):
            prior_failure = read(GLOBAL / 'a3b/campaign_status.json').get('error')
            assert prior_failure, 'Independent order only justified by recorded prior failure'
            status['prior_pipeline_failure'] = prior_failure
            status['execution_order_change'] = 'Isolated kernel timings run while A3B/K3 remain incomplete; shared lock enforced'
            save()
            break
        if a3b.get('complete') and k3.get('k3_campaign_complete'):
            break
        time.sleep(30)
    lock = (GLOBAL / '.pipeline.lock').open('a')
    while True:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(30)
    verify_frozen()
    status['active_stage'] = 'isolated_followup'
    save()
    env = {**os.environ, 'LD_PRELOAD': '', 'PYTHONUNBUFFERED': '1'}
    configs = [(c, r) for r in plan['reps'] for c in plan['cores']]
    random.Random(plan['seed']).shuffle(configs)
    for cores, rep in configs:
        path = OUT / f'next_c{cores}_r{rep}.json'
        if path.exists():
            result = read(path)
            assert result.get('complete') and result.get('plan_sha256') == plan_hash, 'Partial receipt retained; retry requires a new artifact path'
            status['finished_workers'].append(dict(cores=cores, rep=rep, reused=True))
            save()
            continue
        verify_frozen()
        status['active_worker'] = dict(cores=cores, rep=rep)
        save()
        # Restore the permitted physical-core mask for this child only.
        # balanced_affinity narrows it before importing Torch.
        cmd = ['taskset', '-c', '0-119', sys.executable, str(ROOT / 'research/kda_system/next_core_worker.py'),
               '--cores', str(cores), '--rep', str(rep)]
        with (OUT / f'next_c{cores}_r{rep}.log').open('w') as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert read(path).get('complete')
        status['finished_workers'].append(dict(cores=cores, rep=rep))
        status['active_worker'] = None
        save()
        report()
    report()
    status['complete'] = read(OUT / 'next_summary.json').get('complete', False)
    assert status['complete']
    status['active_stage'] = None
    status['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    print('ISOLATED FOLLOWUP COMPLETE', flush=True)
except BaseException as error:
    status['error'] = repr(error)
    status['failed_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    raise
