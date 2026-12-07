"""Pinned, single-host head-TP benchmark and trained output projection.

Launched by tp_run.py with torchrun. Gloo uses loopback, independent rank CPU
sets and identical staged inputs. This does not emulate additional node memory
bandwidth and is not a full SGLang scheduler or multi-node SLO measurement.
"""
from pathlib import Path
import os
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--threads', type=int, required=True)
parser.add_argument('--rep', type=int, required=True)
parser.add_argument('--isa', choices=['default', 'avx512'], required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
assert Path('/.dockerenv').exists()
rank = int(os.environ['RANK'])
world = int(os.environ['WORLD_SIZE'])
assert world in [1, 2, 4, 8] and world * args.threads <= 64
os.sched_setaffinity(0, range(32 + rank * args.threads, 32 + (rank+1) * args.threads))
os.environ['OMP_NUM_THREADS'] = str(args.threads)
import datetime
import hashlib
import json
import math
import random
import statistics
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
root = Path('/workspace')
r = root / 'reports/kda_system'
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.ops.load_library(str(root / '.cache/torch_extensions/kda_system/kda_system.so'))
dist.init_process_group('gloo', timeout=datetime.timedelta(seconds=180))
H, D = 96, 128
local_heads = H // world
lo, hi = rank * local_heads, (rank+1) * local_heads
config = json.loads((r / 'assets/config.json').read_text())
eps = config['text_config']['rms_norm_eps']
hidden_size = config['text_config']['hidden_size']
weight_path = root / '.cache/kda_trained/model-00001-of-000096.selected.safetensors'
with safe_open(weight_path, framework='pt') as weights:
    prefix = 'language_model.model.layers.0.self_attn.'
    full_weight = weights.get_tensor(prefix + 'o_proj.weight')
    local_weight = full_weight[:, lo*D:hi*D].contiguous()
    norm_weight = weights.get_tensor(prefix + 'o_norm.weight').float()
    if rank != 0:
        del full_weight
capture = json.loads((r / 'tp/capture.json').read_text())
assert capture['complete']

def error(a, b):
    diff = a.float() - b.float()
    return {'finite': bool(a.isfinite().all()),
            'normalized_rms': float(diff.square().mean().sqrt() / b.float().square().mean().sqrt().clamp_min(1e-12)),
            'max_abs': float(diff.abs().max())}

def normalize_gate(value, gate):
    result = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + eps)
    return (result * norm_weight * gate.float().sigmoid()).to(torch.bfloat16)

def project(value, gate):
    result = normalize_gate(value, gate).reshape(value.shape[0], -1)
    partial = F.linear(result, local_weight)
    if world > 1:
        dist.all_reduce(partial, op=dist.ReduceOp.SUM)
    return partial

def independent_reference(x, initial):
    q = x['q'].double()
    k = x['k'].double()
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / math.sqrt(D)
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    s = initial.double().clone()
    output = torch.empty_like(q)
    delta = torch.empty_like(q)
    alpha = x['g'].double().exp()
    for n, (start, end) in enumerate(zip(x['cu'][:-1].tolist(), x['cu'][1:].tolist())):
        for token in range(start, end):
            s[n] *= alpha[token][:, None, :]
            d = x['beta'][token].double()[:, None] * (x['v'][token].double() - torch.einsum('hvk,hk->hv', s[n], k[token]))
            delta[token] = d
            s[n] += d[:, :, None] * k[token][:, None, :]
            output[token] = torch.einsum('hvk,hk->hv', s[n], q[token])
    return output.float(), s.float(), delta.float()

# Each rank reads the frozen full trace for validation only, then holds contiguous
# head shards. File access, validation, gathering and state reset are untimed.
cases = []
for receipt in capture['rows']:
    path = root / receipt['native_trace_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['native_trace_sha256']
    x = torch.load(path, weights_only=True)
    path = root / receipt['output_gate_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['output_gate_sha256']
    gate = torch.load(path, weights_only=True)['output_gate']
    cases.append({'name': receipt['name'], 'x': x, 'gate': gate,
                  'initial': torch.zeros(len(x['indices']), H, D, D),
                  'scope': 'Native trained image-only first-attention subgraph; zero prefix.'})
base = next(c for c in cases if c['name'] == 'chat_square')
for batch in [1, 4]:
    x = {}
    for key in ['q', 'k', 'v', 'g', 'beta', 'normalized_k', 'alpha']:
        x[key] = base['x'][key][-1:].repeat((batch,) + (1,) * (base['x'][key].ndim-1)).contiguous()
    x['cu'] = torch.arange(batch+1, dtype=torch.int32)
    x['indices'] = torch.arange(batch, dtype=torch.int32)
    initial = base['x']['oracle_state'].repeat(batch, 1, 1, 1).contiguous()
    x['oracle_output'], x['oracle_state'], x['delta'] = independent_reference(x, initial)
    cases.append({'name': f'replayed_decode_b{batch}', 'x': x,
                  'gate': base['gate'][-1:].repeat(batch, 1, 1), 'initial': initial,
                  'scope': 'Predetermined one-token image-activation replay after retained state; not generated model tokens.'})
variants = []
for chunk in [16, 32, 64]:
    variants.extend([{'name': f'outgoing_direct{chunk}', 'kind': 'update', 'mode': 0, 'chunk': chunk},
                     {'name': f'outgoing_materialized{chunk}', 'kind': 'update', 'mode': 3, 'chunk': chunk},
                     {'name': f'outgoing_fp32{chunk}', 'kind': 'update', 'mode': 1, 'chunk': chunk}])
variants.append({'name': 'outgoing_simd', 'kind': 'update', 'mode': 2, 'chunk': 32})
for kind in ['core', 'projected_core']:
    for name, mode in [('policy', 7), ('materialized', 0), ('simd', 2), ('fp32', 1)]:
        variants.append({'name': kind + '_' + name, 'kind': kind, 'mode': mode, 'chunk': 32})
variants.append({'name': 'allreduce_hidden_bf16', 'kind': 'collective', 'mode': None, 'chunk': None})
rows = []
for case in cases:
    full = case['x']
    T = full['q'].shape[0]
    B = len(full['indices'])
    x = {}
    for key in ['q', 'k', 'v', 'g', 'beta', 'normalized_k', 'alpha', 'delta']:
        x[key] = full[key][:, lo:hi].contiguous()
    x['cu'], x['indices'] = full['cu'], full['indices']
    gate = case['gate'][:, lo:hi].contiguous()
    pool = torch.zeros(B+1, local_heads, D, D)
    initial = case['initial'][:, lo:hi].contiguous()
    collective = torch.empty(T, hidden_size, dtype=torch.bfloat16)
    if rank == 0:
        expected_projection = F.linear(normalize_gate(full['oracle_output'], case['gate']).reshape(T, H*D), full_weight)
    else:
        expected_projection = torch.empty(T, hidden_size, dtype=torch.bfloat16)
    dist.broadcast(expected_projection, src=0)

    def reset(kind):
        pool[:B].copy_(initial)
        if kind == 'collective':
            collective.fill_(float(rank+1))

    def execute(variant):
        kind = variant['kind']
        if kind == 'update':
            return torch.ops.kda_system.update(x['normalized_k'], x['delta'], x['alpha'], pool,
                                              x['indices'], x['cu'], variant['chunk'], variant['mode'])
        if kind == 'collective':
            if world > 1:
                dist.all_reduce(collective, op=dist.ReduceOp.SUM)
            return collective
        output, _ = torch.ops.kda_system.forward(x['q'], x['k'], x['v'], x['g'], x['beta'],
                                                pool, x['indices'], x['cu'], variant['chunk'], variant['mode'])
        return project(output, gate) if kind == 'projected_core' else output

    parity = {}
    for variant in variants:
        reset(variant['kind'])
        result = execute(variant)
        if variant['kind'] == 'collective':
            checks = {'exact_sum': bool(torch.equal(result, torch.full_like(result, world*(world+1)/2)))}
        else:
            checks = {'state': error(pool[:B], full['oracle_state'][:, lo:hi]),
                      'untouched_slot': bool(torch.count_nonzero(pool[B:]) == 0)}
            if variant['kind'] == 'core':
                checks['output'] = error(result, full['oracle_output'][:, lo:hi])
            if variant['kind'] == 'projected_core':
                checks['projected_output'] = error(result, expected_projection)
        assert all(v['finite'] and v['normalized_rms'] < .02 for v in checks.values() if isinstance(v, dict)), (rank, case['name'], variant['name'], checks)
        assert all(v for v in checks.values() if isinstance(v, bool)), (rank, case['name'], variant['name'], checks)
        parity[variant['name']] = checks
    # Installed SGLang wrapper on head shards, plus a boundary-inside-chunk
    # continuation check. No kernel/code dispatch mutation outside this process.
    from sglang_adapter import install
    wrapper = install()
    reset('core')
    wrapped = wrapper.extend(x['q'].unsqueeze(0), x['k'].unsqueeze(0), x['v'].unsqueeze(0),
                             x['g'].unsqueeze(0), x['beta'].unsqueeze(0), ssm_states=pool,
                             cache_indices=x['indices'], query_start_loc=x['cu'])
    # extend returns the wrapper's ordinary output tuple; inspect its contract.
    if isinstance(wrapped, tuple):
        wrapped = wrapped[0]
    wrapper_check = error(wrapped.reshape(T, local_heads, D), full['oracle_output'][:, lo:hi])
    assert wrapper_check['finite'] and wrapper_check['normalized_rms'] < .02
    continuation = None
    if B == 1 and T > 17:
        reset('core')
        parts = []
        for start, end in [(0, 17), (17, T)]:
            output, _ = torch.ops.kda_system.forward(
                x['q'][start:end], x['k'][start:end], x['v'][start:end], x['g'][start:end], x['beta'][start:end],
                pool, x['indices'], torch.tensor([0, end-start], dtype=torch.int32), 32, 7)
            parts.append(output)
        continuation = {'output': error(torch.cat(parts), full['oracle_output'][:, lo:hi]),
                        'state': error(pool[:B], full['oracle_state'][:, lo:hi])}
        assert all(v['finite'] and v['normalized_rms'] < .02 for v in continuation.values())
    local_meta = {'rank': rank, 'affinity': sorted(os.sched_getaffinity(0)),
                  'head_range': [lo, hi], 'parity': parity, 'wrapper': wrapper_check,
                  'continuation': continuation}
    rank_meta = [None] * world
    dist.all_gather_object(rank_meta, local_meta)
    times = {v['name']: [] for v in variants}
    orders = []
    for variant in variants:
        reset(variant['kind'])
        execute(variant)
    randomizer = random.Random(190201 + args.rep)
    for window in range(7):
        order = list(range(len(variants)))
        randomizer.shuffle(order)
        orders.append([variants[i]['name'] for i in order])
        for i in order:
            variant = variants[i]
            reset(variant['kind'])
            dist.barrier()  # Outside timing; control measurement-start skew.
            start = time.perf_counter_ns()
            execute(variant)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            local_time = torch.tensor([elapsed], dtype=torch.float64)
            rank_time = [torch.empty_like(local_time) for _ in range(world)]
            dist.all_gather(rank_time, local_time)  # Untimed instrumentation.
            times[variant['name']].append([float(t.item()) for t in rank_time])
    if rank == 0:
        timing_rows = {}
        for name, windows in times.items():
            maximums = [max(values) for values in windows]
            timing_rows[name] = {'median_max_rank_ms': statistics.median(maximums),
                                 'max_rank_windows_ms': maximums, 'rank_windows_ms': windows}
        rows.append({'case': case['name'], 'scope': case['scope'], 'lengths': (x['cu'][1:] - x['cu'][:-1]).tolist(),
                     'tokens': T, 'batch': B, 'heads_per_rank': local_heads,
                     'active_state_bytes_per_rank': B * local_heads * D * D * 4,
                     'allreduce_payload_bytes': T * hidden_size * 2,
                     'rank_checks': rank_meta, 'variants': timing_rows, 'orders': orders})
        result = {'complete': False, 'world_size': world, 'threads_per_rank': args.threads,
                  'aggregate_worker_budget': world*args.threads, 'isa': args.isa, 'rep': args.rep,
                  'backend': 'gloo', 'socket_interface': os.environ.get('GLOO_SOCKET_IFNAME'),
                  'hidden_size': hidden_size, 'rows': rows,
                  'kernel_source_sha256': hashlib.sha256((root/'research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),
                  'worker_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'scope': 'Single-host head TP and trained post-core norm/gate/row projection plus BF16 AllReduce. Max rank duration per window; not extra node capacity, full attention layer or model SLO.'}
        Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
        print('TP CASE', world, args.threads, args.isa, args.rep, case['name'],
              {name: values['median_max_rank_ms'] for name, values in timing_rows.items()}, flush=True)
if rank == 0:
    result['complete'] = True
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
dist.destroy_process_group()
