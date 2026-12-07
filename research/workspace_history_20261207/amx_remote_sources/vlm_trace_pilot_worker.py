"""KDA shape replay for production-derived VLM workloads, inside Docker.

This is a synthetic-activation operator pilot, not trained VLM execution,
end-to-end production replay or Qwen2.5-VL acceleration.
"""
from pathlib import Path
import argparse, os
assert Path('/.dockerenv').exists()
p = argparse.ArgumentParser(); p.add_argument('--cores', type=int, required=True); p.add_argument('--rep', type=int, required=True)
a = p.parse_args()
from balanced_affinity import configure, verify
cpus = configure(a.cores)
import hashlib, json, math, random, statistics, time, torch
ROOT = Path('/workspace'); REPORT = ROOT / 'reports/vlm_production_traces'
torch.set_num_threads(a.cores); torch.set_num_interop_threads(1); torch.set_grad_enabled(False)
for name in ['kda_system','kda_optimality']:
    torch.ops.load_library(str(ROOT/'.cache/torch_extensions'/name/(name+'.so')))
affinity = verify(a.cores, cpus)
plan_path = REPORT/'pilot_cases.json'; plan = json.loads(plan_path.read_text()); assert plan['complete'] and plan['frozen_before_timings']
rows = []; order_rng = random.Random(8814+a.rep)
for i, case in enumerate(plan['rows']):
    T = case['total_input_tokens']; H, D = 96, 128
    generator = torch.Generator().manual_seed(209310+i)
    q = torch.randn(T,H,D,generator=generator,dtype=torch.bfloat16)*.1
    k = torch.randn(T,H,D,generator=generator,dtype=torch.bfloat16)*.1
    v = torch.randn(T,H,D,generator=generator,dtype=torch.bfloat16)*.1
    g = -(.01+.08*torch.rand(T,H,D,generator=generator))
    beta = .1+.8*torch.rand(T,H,generator=generator)
    initial = torch.randn(2,H,D,D,generator=generator)*.005; pool = initial.clone()
    idx = torch.tensor([0],dtype=torch.int32); cu = torch.tensor([0,T],dtype=torch.int32)
    nk = (k.float()/torch.sqrt(k.float().square().sum(-1,keepdim=True)+1e-6)).contiguous()
    alpha = g.exp().contiguous()
    # Independent synthetic outgoing deltas; not extracted from a trained solve.
    delta = torch.randn(T,H,D,generator=generator)*.05
    def reset(): pool.copy_(initial)
    def run(name):
        if name=='core_baseline': return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)[0]
        if name=='core_optimized': return torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,32,7,7)[0]
        if name=='outgoing_materialized': return torch.ops.kda_optimality.update(nk,delta,alpha,pool,idx,cu,64,17,128,0)
        if name=='outgoing_generic_lean': return torch.ops.kda_optimality.update(nk,delta,alpha,pool,idx,cu,64,16,128,0)
        if name=='outgoing_fused': return torch.ops.kda_optimality.update(nk,delta,alpha,pool,idx,cu,64,28,128,0)
        raise AssertionError(name)
    def error(x,y):
        d=x.float()-y.float()
        return dict(finite=bool(x.isfinite().all()),nrms=float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12)))
    reset(); baseline=run('core_baseline').clone(); baseline_state=pool.clone()
    reset(); actual=run('core_optimized').clone(); checks={'core_output':error(actual,baseline),'core_state':error(pool,baseline_state)}
    # Independently evaluate a prefix using FP64 recurrence and original state.
    previous=torch.get_num_threads(); torch.set_num_threads(1)
    s=initial[0].double().clone(); n=min(33,T); oracle=[]
    for t in range(n):
        kt=k[t].double(); kt=kt/(kt.square().sum(-1,keepdim=True)+1e-6).sqrt()
        qt=q[t].double(); qt=qt/(qt.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(D)
        s*=alpha[t].double()[:,None,:]
        change=beta[t].double()[:,None]*(v[t].double()-torch.einsum('hvk,hk->hv',s,kt))
        s+=change[:,:,None]*kt[:,None,:]; oracle.append(torch.einsum('hvk,hk->hv',s,qt))
    torch.set_num_threads(previous)
    expected=torch.stack(oracle); checks['core_optimized_fp64_prefix']=error(actual[:n],expected)
    # Independent block affine update, in FP32, covering the entire outgoing
    # sequence; the separately validated prefix recurrence covers core semantics.
    previous=torch.get_num_threads(); torch.set_num_threads(1)
    expected_state=initial[0].clone()
    for lo in range(0,T,32):
        aa=alpha[lo:lo+32]; kk=nk[lo:lo+32]; dd=delta[lo:lo+32]
        suffix=torch.flip(torch.cumprod(torch.flip(aa,[0]),dim=0),[0])/aa
        expected_state*=aa.prod(0)[:,None,:]
        expected_state+=torch.einsum('thv,thk->hvk',dd,kk*suffix)
    torch.set_num_threads(previous)
    for variant in ['outgoing_materialized','outgoing_generic_lean','outgoing_fused']:
        reset(); run(variant); checks[variant+'_state']=error(pool[0],expected_state)
        assert torch.equal(pool[1],initial[1])
    assert all(x['finite'] and x['nrms']<.02 for x in checks.values()),(case['pilot_id'],checks)
    variants=['core_baseline','core_optimized','outgoing_materialized','outgoing_generic_lean','outgoing_fused']
    for variant in variants:
        for _ in range(2):reset(); run(variant)
    times={z:[] for z in variants}; orders=[]
    for window in range(7):
        order=variants.copy();order_rng.shuffle(order);orders.append(order)
        for variant in order:
            reset();start=time.perf_counter_ns();run(variant);times[variant].append((time.perf_counter_ns()-start)/1e6)
    medians={k:statistics.median(v) for k,v in times.items()}
    row=dict(case=case,heads=H,head_dim=D,batch=1,checks=checks,windows_ms=times,median_ms=medians,
             core_speedup=medians['core_baseline']/medians['core_optimized'],
             outgoing_speedup=medians['outgoing_materialized']/medians['outgoing_fused'],
             outgoing_speedup_vs_lean=medians['outgoing_generic_lean']/medians['outgoing_fused'],orders=orders,
             activation_seed=209310+i,activation_origin='Synthetic BF16 QKV and gates; shape from a generated ServeGen request')
    rows.append(row)
    record=dict(complete=False,cores=a.cores,rep=a.rep,rows=rows,affinity=affinity,
                plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                extension_sha256={name:hashlib.sha256((ROOT/'.cache/torch_extensions'/name/(name+'.so')).read_bytes()).hexdigest() for name in ['kda_system','kda_optimality']},
                source_revision=json.loads((REPORT/'servegen_receipt.json').read_text())['revision'],
                scope='Synthetic-activation KDA operator shape replay, H96 D128 B1; 7 randomized windows; initial-state reset excluded. Both core variants use AMX. Outgoing compares fixed C64/V128 AMX variants: materialized weighted keys (flags17), generic lean direct packing/gather (flags16), and paired scan/block transpose (flags28). No best-of-grid comparison. No encoder, trained prompts, scheduler, image processor or generated output timing.',
                ld_preload=os.environ.get('LD_PRELOAD',''))
    (REPORT/f'pilot_c{a.cores}_r{a.rep}.json').write_text(json.dumps(record,indent=2)+'\n')
    print('TRACE PILOT',a.cores,a.rep,case['pilot_id'],T,{k:round(v,3) for k,v in medians.items()},flush=True)
record['complete']=True
(REPORT/f'pilot_c{a.cores}_r{a.rep}.json').write_text(json.dumps(record,indent=2)+'\n')
