"""Matched follow-up timings; launched after the existing ServeGen campaigns."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import statistics
import time

assert Path('/.dockerenv').exists()
p = argparse.ArgumentParser()
p.add_argument('--cores', type=int, required=True)
p.add_argument('--rep', type=int, required=True)
p.add_argument('--preflight', action='store_true')
args = p.parse_args()
ROOT = Path('/workspace')
OUT = ROOT / 'reports/kda_system/experiment_followup_20261106'
PLAN = OUT / 'next_plan.json'
plan = json.loads(PLAN.read_text())
assert plan['frozen_before_timing']
for rel, expected in plan['artifact_sha256'].items():
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
if args.preflight:
    assert args.cores == 1 and len(os.sched_getaffinity(0)) == 1
    cpus = sorted(os.sched_getaffinity(0))
    affinity = dict(cpus=cpus, scope='One-core numerical preflight only')
else:
    assert args.cores in plan['cores'] and args.rep in plan['reps']
    from balanced_affinity import configure, verify
    cpus = configure(args.cores)

import torch

torch.set_num_threads(args.cores)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
for name in ['kda_optimality', 'kda_next', 'kda_cpu_resources']:
    torch.ops.load_library(str(ROOT / '.cache/torch_extensions' / name / (name + '.so')))
if not args.preflight:
    affinity = verify(args.cores, cpus)
rng = random.Random(plan['seed'] + args.rep)
torch.manual_seed(plan['seed'])
rows = []
result = dict(
    complete=False, cores=args.cores, rep=args.rep, preflight=args.preflight,
    affinity=affinity, plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
    worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    library_sha256={name: hashlib.sha256((ROOT / '.cache/torch_extensions' / name / (name + '.so')).read_bytes()).hexdigest() for name in ['kda_optimality', 'kda_next', 'kda_cpu_resources']},
    rows=rows, scope='Numerical execution of all planned geometries; no timing result' if args.preflight else plan['scope'])
path = OUT / ('next_worker_preflight.json' if args.preflight else f'next_c{args.cores}_r{args.rep}.json')
assert not path.exists(), 'Never overwrite a receipt'


def save():
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(path)


def measure(variants, reset):
    if args.preflight:
        return dict(numerical_only=True)
    # Repeated calls evolve the state. Equal counts give every variant the
    # same state trajectory and the same number of allocation/call boundaries.
    warm_ms, warm_samples = {}, {}
    times = {name: [] for name in variants}
    warm_order = list(variants)
    rng.shuffle(warm_order)
    for name in warm_order:
        reset()
        variants[name]()
        samples = []
        for _ in range(plan['calibration_samples']):
            reset()
            start = time.perf_counter_ns()
            variants[name]()
            samples.append(max(1e-6, (time.perf_counter_ns() - start) / 1e6))
        warm_samples[name] = samples
        warm_ms[name] = statistics.median(samples)
    # Target the slower path to bound paired windows; all variants use the
    # same call count and state trajectory. Record the calibration explicitly.
    count = max(1, min(plan['max_calls'], math.ceil(plan['min_window_ms'] / max(warm_ms.values()))))
    orders = []
    for _ in range(plan['windows']):
        order = list(variants)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            reset()
            start = time.perf_counter_ns()
            for _ in range(count):
                variants[name]()
            times[name].append((time.perf_counter_ns() - start) / 1e6 / count)
    return dict(
        orders=orders, warm_order=warm_order, calibration_ms=warm_samples, calibration_median_ms=warm_ms, matched_calls_per_window=count,
        variants={name: dict(calls_per_window=count, windows_ms=times[name], median_ms=statistics.median(times[name])) for name in variants})


for case in plan['core_cases']:
    H, lengths = case['heads'], case['lengths']
    T, B = sum(lengths), len(lengths)
    if case.get('trace'):
        trace = ROOT / case['trace']
        assert hashlib.sha256(trace.read_bytes()).hexdigest() == case['trace_sha256']
        x = torch.load(trace, weights_only=True)
        assert B == 1
        q, k, v, g, beta = [x[key][:T] for key in ['q', 'k', 'v', 'g', 'beta']]
        assert q.shape[:2] == (T, H)
        initial, idx = x['pool'].clone(), x['idx']
        assert idx.numel() == B
        cu = torch.tensor([0, T], dtype=torch.int32)
    else:
        q = torch.randn(T, H, 128, dtype=torch.bfloat16)
        k, v = torch.randn_like(q), torch.randn_like(q) * .1
        g, beta = -torch.rand(T, H, 128) * 2, torch.rand(T, H)
        initial = torch.randn(B + 1, H, 128, 128) * .01
        idx = torch.arange(B, dtype=torch.int32)
        cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    pool = initial.clone()
    reset = lambda: pool.copy_(initial)
    variants = {'current': lambda: torch.ops.kda_optimality.forward(q, k, v, g, beta, pool, idx, cu, 32, 7, 7)}
    for name, flags in [('focused_workspace', 15), ('padding_only', 23), ('combined', 31)]:
        variants[name] = lambda f=flags: torch.ops.kda_next.forward(q, k, v, g, beta, pool, idx, cu, 32, 7, f)
    reset()
    reference = variants['current']()[0].clone()
    reference_state = pool.clone()
    for name, call in variants.items():
        reset()
        o = call()[0]
        assert torch.equal(o, reference) and torch.equal(pool, reference_state), name
    row = dict(case=case['name'], boundary='complete_activated_KDA', heads=H, lengths=lengths,
               bitwise_to_current=True, **measure(variants, reset))
    rows.append(row)
    save()
    print('NEXT CORE', args.cores, args.rep, case['name'], 'numerical pass' if args.preflight else {name: round(z['median_ms'], 4) for name, z in row['variants'].items()}, flush=True)
    del q, k, v, g, beta, pool, initial, reference, reference_state

for case in plan['bridge_cases']:
    T, H = case['tokens'], case['heads']
    raw = torch.randn(T, H, 128)
    raw_beta, A, bias = torch.randn(T, H), torch.linspace(-2, 2, H), torch.randn(H * 128)
    bound = case['lower_bound']
    idx, cu = torch.tensor([0], dtype=torch.int32), torch.tensor([0, T], dtype=torch.int32)
    q = torch.randn(T, H, 128, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q) * .1
    initial = torch.randn(2, H, 128, 128) * .01
    pool = initial.clone()

    def python_prepare():
        gate = raw.float().reshape(1, T, H, 128) + bias.float().reshape(1, 1, H, 128)
        factor = A.float().reshape(1, 1, H, 1).exp()
        gate = bound * torch.sigmoid(factor * gate) if bound < 0 else -factor * torch.nn.functional.softplus(gate)
        return gate[0].contiguous(), raw_beta.float().reshape(T, H).sigmoid().contiguous()

    def fused_prepare():
        return torch.ops.kda_next.prepare(raw, raw_beta, A, bias, bound, True)

    def resource_prepare():
        return torch.ops.kda_cpu_resources.prepare(raw, raw_beta, A, bias, bound, True)

    g, b = python_prepare()
    ng, nb = fused_prepare()
    rg, rb = resource_prepare()
    assert torch.equal(rg, ng) and torch.equal(rb, nb)
    assert torch.allclose(g, ng, atol=2e-6, rtol=2e-6) and torch.allclose(b, nb, atol=2e-7, rtol=2e-6)

    def current_call():
        gate, beta = python_prepare()
        return torch.ops.kda_optimality.forward(q, k, v, gate, beta, pool, idx, cu, 32, 7, 7)

    def next_call():
        gate, beta = fused_prepare()
        return torch.ops.kda_next.forward(q, k, v, gate, beta, pool, idx, cu, 32, 7, 31)

    def resource_call():
        gate, beta = resource_prepare()
        return torch.ops.kda_next.forward(q, k, v, gate, beta, pool, idx, cu, 32, 7, 31)

    reset = lambda: pool.copy_(initial)
    reset()
    ref = current_call()[0].float().clone()
    refstate = pool.clone()
    reset()
    o = next_call()[0].float()
    nrms = float((o - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12))
    snrms = float((pool - refstate).square().mean().sqrt() / refstate.square().mean().sqrt().clamp_min(1e-12))
    assert nrms < .02 and snrms < .02
    original_out, original_state = o.clone(), pool.clone()
    reset()
    resource_out = resource_call()[0].float()
    assert torch.equal(original_out, resource_out) and torch.equal(original_state, pool)
    for boundary, variants in [
        ('raw_gate_bridge', {'current': python_prepare, 'combined': fused_prepare, 'resource_policy': resource_prepare}),
        ('raw_gate_plus_complete_KDA', {'current': current_call, 'combined': next_call, 'resource_policy': resource_call})]:
        row = dict(case=case['name'], boundary=boundary, heads=H, lengths=[T], lower_bound=bound,
                   raw_dtype=str(raw.dtype), beta_is_raw=True, output_normalized_rms=nrms,
                   state_normalized_rms=snrms, **measure(variants, reset))
        rows.append(row)
        save()
        print('NEXT BRIDGE', args.cores, args.rep, case['name'], boundary,
              'numerical pass' if args.preflight else {name: round(z['median_ms'], 4) for name, z in row['variants'].items()}, flush=True)
    del raw, raw_beta, A, bias, q, k, v, initial, pool, ref, refstate

result['complete'] = True
result['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
save()
print('NEXT WORKER COMPLETE', args.cores, args.rep, 'preflight' if args.preflight else 'timing', flush=True)
