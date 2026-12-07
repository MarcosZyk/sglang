"""Independent, prespecified CPU mechanism verification; separate from primary timings."""
from pathlib import Path
import argparse,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();cpus=configure(a.cores)
import hashlib,json,random,statistics,time,torch
root=Path('/workspace');r=root/'reports/kda_system';torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for module in ['kda_system','kda_mechanism']:
    torch.ops.load_library(str(root/'.cache/torch_extensions'/module/(module+'.so')))
affinity=verify(a.cores,cpus)
manifest=json.loads((r/'native_traces.json').read_text());out=[];rng=random.Random(190761+a.rep)
def err(x,y):
    d=x.float()-y.float();return {'finite':bool(x.isfinite().all()),'normalized_rms':float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12))}
# A few independent recurrence/tail checks are not timed and run once.
semantic=[]
if a.cores==32 and a.rep==0:
    gen=torch.Generator().manual_seed(7819)
    for T in [1,17,65,257]:
        H=4;k=torch.randn(T,H,128,generator=gen)*.1;delta=torch.randn(T,H,128,generator=gen)*.1
        alpha=torch.rand(T,H,128,generator=gen)*.5+.5;initial=torch.randn(2,H,128,128,generator=gen)*.01
        idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,T],dtype=torch.int32)
        ref=initial[0].double().clone()
        for t in range(T):ref=ref*alpha[t].double()[:,None,:]+delta[t].double()[:,:,None]*k[t].double()[:,None,:]
        for C in [16,32,64]:
            direct=initial.clone();torch.ops.kda_mechanism.update(k,delta,alpha,direct,idx,cu,C,0)
            materialized=initial.clone();torch.ops.kda_mechanism.update(k,delta,alpha,materialized,idx,cu,C,5)
            e=err(materialized[0],ref);assert e['finite'] and e['normalized_rms']<.02
            assert torch.equal(direct,materialized) and torch.equal(materialized[1],initial[1])
            semantic.append({'tokens':T,'chunk':C,'independent_FP64_error':e,'bitwise_equal_to_direct':True,'unused_slot_unchanged':True})
for case in ['large_observation','four_requests']:
    rec=next(z for z in manifest['rows'] if z['name']==case);path=root/rec['trace_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['trace_sha256'];full=torch.load(path,weights_only=True)
    for H in [24,96]:
        x={k:full[k][:,:H].contiguous() for k in ['normalized_k','delta','alpha']};expected=full['oracle_state'][:,:H].contiguous();idx=full['indices'];cu=full['cu'];B=len(idx);pool=torch.zeros(B+1,H,128,128)
        variants=[(f'{name}{C}',C,mode) for C in [16,32,64] for name,mode in [('direct',0),('weighted_only_mat',5),('original_mat',3)]]
        checks={};times={name:[] for name,_,_ in variants};orders=[]
        for C in [16,32,64]:
            pool.zero_();torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,0);original=pool.clone()
            pool.zero_();torch.ops.kda_mechanism.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,0);assert torch.equal(pool,original),'source-copy direct differs'
        for name,C,mode in variants:
            for _ in range(3):pool.zero_();torch.ops.kda_mechanism.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,mode)
            e=err(pool[:B],expected);assert e['finite'] and e['normalized_rms']<.02 and bool(pool[B:].count_nonzero()==0),(case,H,name,e)
            if mode==5:
                mat=pool.clone();pool.zero_();torch.ops.kda_mechanism.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,0);assert torch.equal(mat,pool);e['bitwise_equal_to_direct']=True
            checks[name]=e
        for win in range(15):
            order=variants.copy();rng.shuffle(order);orders.append([z[0] for z in order])
            for name,C,mode in order:
                pool.zero_();begin=time.perf_counter_ns();torch.ops.kda_mechanism.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,mode);times[name].append((time.perf_counter_ns()-begin)/1e6)
        out.append({'case':case,'heads':H,'lengths':rec['lengths'],'batch':B,'trace_sha256':rec['trace_sha256'],'variants':{name:{'median_ms':statistics.median(v),'windows_ms':v} for name,v in times.items()},'orders':orders,'checks':checks})
        print('MECHANISM',a.cores,a.rep,case,H,{k:round(statistics.median(v),4) for k,v in times.items()},flush=True)
result={'complete':True,'classification':'New mechanism-control study, not pooled with primary performance claims','cores':a.cores,'rep':a.rep,'affinity':affinity,'ld_preload':os.environ.get('LD_PRELOAD',''),'rows':out,'independent_semantic_checks':semantic,'worker_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'control_source_sha256':hashlib.sha256((root/'research/kda_system/kda_mechanism_control.cpp').read_bytes()).hexdigest(),'published_source_sha256':hashlib.sha256((root/'research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),'scope':'3 warmups and 15 randomized windows; same canonical state/delta gather/GEMM in direct vs weighted_only_mat. CPU only, no GPU model calibration, no new optimized implementation.'}
Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
