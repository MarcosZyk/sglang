"""Single layout factor: identical resident combined conv, CM versus TM input."""
from pathlib import Path
import argparse,os,json,time,resource,random,statistics,hashlib
assert Path('/.dockerenv').exists();p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/bridge_diagnosis_20261109/layout';plan=json.loads((O/'plan.json').read_text())
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h
from balanced_affinity_causal import configure,verify
cpus=configure(a.cores);os.environ.pop('OMP_WAIT_POLICY',None)
import torch
import torch.nn.functional as F
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);aff=verify(a.cores,cpus)
import sys
sys.path.insert(0,str(R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis'));import fp32_conv
c=torch.load(R/'reports/kda_system/bridge_diagnosis_20261109/capture/conv.pt',weights_only=True);C,T=c['x'].shape;W=c['weight'].shape[-1];assert T==2048
x=torch.empty_strided(c['x'].shape,c['x_stride'],dtype=c['x'].dtype);x.copy_(c['x']);state=c['conv_states'].clone();initial=state.clone();has=c['has_initial_state'].clone();setup=time.perf_counter_ns();xf=torch.empty_like(x,dtype=torch.float32);cm=torch.empty(C,T+W-1);tm=torch.empty_strided((C,T+W-1),(1,C),dtype=torch.float32)
for z in [xf,cm,tm]:z.zero_()
setup_ms=(time.perf_counter_ns()-setup)/1e6
path=O/f'c{a.cores}_r{a.rep}.json';assert not path.exists();rec=dict(complete=False,cores=a.cores,rep=a.rep,affinity=aff,setup_ms=setup_ms,rows=[],checks={},backend_traces={})
def save():path.write_text(json.dumps(rec,indent=2)+'\n')
def reset():state.copy_(initial)
def base():return fp32_conv.prefill(x,c['weight'],c['bias'],c['activation'],state,has,c['cache_indices'],c['query_start_loc'],c['seq_lens_cpu'])
def fn(ext):
 out=torch.empty_like(x);history=state[0].float() if bool(has[0]) else torch.zeros(C,W-1);xf.copy_(x);torch.cat((history,xf),dim=1,out=ext);y=F.conv1d(ext.unsqueeze(0),c['weight'].unsqueeze(1),groups=C).squeeze(0);F.silu(y,inplace=True);out.copy_(y);state[0].copy_(ext[:,-(W-1):]);return out
calls={'original_A':base,'original_B':base,'combined_CM_A':lambda:fn(cm),'combined_CM_B':lambda:fn(cm),'combined_TM_A':lambda:fn(tm),'combined_TM_B':lambda:fn(tm)}
reset();ref=base().clone();st=state.clone()
for n,f in calls.items():
 reset();out=f();fresh=torch.equal(out,ref) and torch.equal(state,st);has.fill_(True);out2=f().clone();st2=state.clone();state.copy_(st);ref2=base();continued=torch.equal(out2,ref2) and torch.equal(state,st2);has.copy_(c['has_initial_state']);rec['checks'][n]=dict(fresh_bitwise=fresh,continued_bitwise=continued);save();assert fresh and continued,n
for f in calls.values():
 for _ in range(2):reset();f()
rng=random.Random(plan['seed']+a.rep)
for i in range(9):
 names=list(calls);rng.shuffle(names);win=dict(round=i,order=names,variants={})
 for n in names:
  reset();u=resource.getrusage(resource.RUSAGE_SELF);s=[int(z) for z in Path('/proc/thread-self/schedstat').read_text().split()];t=time.perf_counter_ns();out=calls[n]();wall=time.perf_counter_ns()-t;v=resource.getrusage(resource.RUSAGE_SELF);s1=[int(z) for z in Path('/proc/thread-self/schedstat').read_text().split()];win['variants'][n]=dict(wall_ms=wall/1e6,minor_faults=v.ru_minflt-u.ru_minflt,major_faults=v.ru_majflt-u.ru_majflt,system_ms=(v.ru_stime-u.ru_stime)*1000,user_ms=(v.ru_utime-u.ru_utime)*1000,runqueue_ms=(s1[1]-s[1])/1e6);del out
 rec['rows'].append(win);save()
if a.cores==64 and a.rep==0:
 for name,ext in [('CM',cm),('TM',tm)]:
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,profile_memory=True) as prof:F.conv1d(ext.unsqueeze(0),c['weight'].unsqueeze(1),groups=C)
  rec['backend_traces'][name]=[dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,self_memory_bytes=e.self_cpu_memory_usage,cpu_memory_bytes=e.cpu_memory_usage,shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True)]
rec['complete']=True;save();print('CONV LAYOUT',a.cores,a.rep,{n:round(statistics.median(w['variants'][n]['wall_ms'] for w in rec['rows']),3) for n in calls},flush=True)
