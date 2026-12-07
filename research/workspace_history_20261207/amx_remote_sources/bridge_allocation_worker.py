"""Paired exact-bridge controls on real captured tensors; Docker only."""
from pathlib import Path
import argparse,os,json,hashlib,time,statistics,random,resource,datetime
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--allocator',choices=['default','retained'],required=True);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/bridge_diagnosis_20261109/allocation';plan=json.loads((O/'plan.json').read_text())
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
assert os.environ.get('LD_PRELOAD')==''
assert os.environ.get('MALLOC_MMAP_THRESHOLD_')==('1073741824' if a.allocator=='retained' else None)
from balanced_affinity_causal import configure,verify
cpus=configure(a.cores);os.environ.pop('OMP_WAIT_POLICY',None)
import torch
import torch.nn.functional as F
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
affinity=verify(a.cores,cpus)
import sys
sys.path.insert(0,str(R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis'))
import fp32_conv
path=O/f'c{a.cores}_r{a.rep}_{a.allocator}.json';assert not path.exists()
rec=dict(complete=False,cores=a.cores,rep=a.rep,allocator=a.allocator,environment={k:os.environ.get(k) for k in ['LD_PRELOAD','MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_']},affinity=affinity,rows=[],plan_sha256=hashlib.sha256((O/'plan.json').read_bytes()).hexdigest())
def save():
 t=path.with_suffix('.tmp');t.write_text(json.dumps(rec,indent=2)+'\n');t.replace(path)
def restore(value,stride):
 out=torch.empty_strided(value.shape,stride,dtype=value.dtype);out.copy_(value);return out
conv=torch.load(R/'reports/kda_system/bridge_diagnosis_20261109/capture/conv.pt',weights_only=True)
norm=torch.load(R/'reports/kda_system/bridge_diagnosis_20261109/capture/norm.pt',weights_only=True)
rng=random.Random(plan['seed']+a.rep)
def windows(row,calls,reset):
 for name,fn in calls.items():
  for _ in range(2):reset();fn()
 for r in range(plan['windows']):
  order=list(calls);rng.shuffle(order);win=dict(round=r,order=order,variants={})
  for name in order:
   reset();before=resource.getrusage(resource.RUSAGE_SELF);s0=[int(z) for z in Path('/proc/thread-self/schedstat').read_text().split()];cpu=time.thread_time_ns();t=time.perf_counter_ns();out=calls[name]();wall=time.perf_counter_ns()-t;cpun=time.thread_time_ns()-cpu;after=resource.getrusage(resource.RUSAGE_SELF);s1=[int(z) for z in Path('/proc/thread-self/schedstat').read_text().split()]
   win['variants'][name]=dict(wall_ms=wall/1e6,caller_cpu_ms=cpun/1e6,process_user_ms=(after.ru_utime-before.ru_utime)*1000,process_system_ms=(after.ru_stime-before.ru_stime)*1000,minor_faults=after.ru_minflt-before.ru_minflt,major_faults=after.ru_majflt-before.ru_majflt,runqueue_ms=(s1[1]-s0[1])/1e6)
   del out
  row['windows'].append(win);save()
 print('REAL BRIDGE',a.cores,a.rep,a.allocator,row['operator'],row['tokens'],{n:round(statistics.median(w['variants'][n]['wall_ms'] for w in row['windows']),3) for n in calls},flush=True)
for T in plan['lengths']:
 C,W=conv['weight'].shape;assert C==12288 and W==4 and conv['x'].shape[1]>=T
 x=restore(conv['x'][:,:T],conv['x_stride']);w=conv['weight'];bias=conv['bias'];state=restore(conv['conv_states'],conv['state_stride']);initial=state.clone();ids=conv['cache_indices'];cu=torch.tensor([0,T],dtype=torch.int32);has=conv['has_initial_state'].clone();assert len(ids)==1
 def reset():state.copy_(initial)
 def base():return fp32_conv.prefill(x,w,bias,conv['activation'],state,has,ids,cu,[T])
 setup=time.perf_counter_ns();xf=torch.empty_like(x,dtype=torch.float32);ext=torch.empty(C,T+W-1);ext_tm=torch.empty_strided((C,T+W-1),(1,C),dtype=torch.float32)
 for z in [xf,ext,ext_tm]:z.zero_()
 setup_ms=(time.perf_counter_ns()-setup)/1e6
 def candidate(cache=False,tokenmajor=False,inplace=False,direct=False):
  result=torch.empty_like(x);history=state[0].float() if bool(has[0]) else torch.zeros(C,W-1)
  if cache:
   xf.copy_(x);e=ext_tm if tokenmajor else ext;torch.cat((history,xf),dim=1,out=e)
  else:e=torch.cat((history,x.float()),dim=1)
  output=F.conv1d(e.unsqueeze(0),w.unsqueeze(1),bias=bias,groups=C).squeeze(0)
  if conv['activation']=='silu':output=F.silu(output,inplace=inplace)
  result.copy_(output if direct else output.to(x.dtype));state[0].copy_(e[:,-(W-1):]);return result
 calls={'original_A':base,'original_B':base,'source_copy':lambda:candidate(),'cached_input':lambda:candidate(cache=True),'cached_tokenmajor':lambda:candidate(cache=True,tokenmajor=True),'inplace_silu':lambda:candidate(inplace=True),'direct_output_cast':lambda:candidate(direct=True),'combined':lambda:candidate(cache=True,tokenmajor=True,inplace=True,direct=True)}
 reset();reference=base().clone();reference_state=state.clone();checks={}
 for name,fn in calls.items():
  reset();out=fn();checks[name]=dict(bitwise=bool(torch.equal(out,reference)),state_bitwise=bool(torch.equal(state,reference_state)),max_abs=float((out.float()-reference.float()).abs().max()))
  # Re-enter each branch with an actual nonzero continuation window.
  state.copy_(reference_state);has.fill_(True);out2=fn().clone();st2=state.clone();state.copy_(reference_state);ref2=base();checks[name]['continued_bitwise']=bool(torch.equal(out2,ref2));checks[name]['continued_state_bitwise']=bool(torch.equal(state,st2));has.copy_(conv['has_initial_state'])
  rec.setdefault('validation',[]).append(dict(operator='conv',tokens=T,label=name,checks=checks[name]));save()
  assert all(checks[name][k] for k in ['bitwise','state_bitwise','continued_bitwise','continued_state_bitwise']),(name,checks[name])
 row=dict(operator='conv',tokens=T,checks=checks,input_stride=list(x.stride()),workspace_setup_ms=setup_ms,workspace_bytes=sum(z.numel()*z.element_size() for z in [xf,ext,ext_tm]),windows=[]);rec['rows'].append(row);save();windows(row,calls,reset)
 del calls,x,xf,ext,ext_tm,state,initial,reference,reference_state
 x=restore(norm['x'][:,:T],norm['x_stride']);g=restore(norm['g'][:T],norm['g_stride']);weight=norm['weight'];bias=norm['bias'];eps=norm['eps']
 def normal(reuse_x=False):
  xf=x.float();other=xf if reuse_x else x.float();normalized=xf*torch.rsqrt(other.square().mean(-1,keepdim=True)+eps)
  if weight is not None:normalized=normalized*weight.float()
  if bias is not None:normalized=normalized+bias.float()
  return (normalized*g.float().sigmoid()).to(x.dtype)
 setup=time.perf_counter_ns();names=['xf','xf2','sq','scaled','weighted','biased','product'];workspace={n:torch.empty_like(x,dtype=torch.float32) for n in names};workspace.update({n:torch.empty_like(g,dtype=torch.float32) for n in ['gf','sig']});small=list(x.shape);small[-1]=1;workspace.update({n:torch.empty(small,dtype=torch.float32) for n in ['mean','eps','inv']})
 for z in workspace.values():z.zero_()
 setup_ms=(time.perf_counter_ns()-setup)/1e6
 def resident():
  b=workspace;b['xf'].copy_(x);b['xf2'].copy_(x);torch.mul(b['xf2'],b['xf2'],out=b['sq']);torch.mean(b['sq'],dim=-1,keepdim=True,out=b['mean']);torch.add(b['mean'],eps,out=b['eps']);torch.rsqrt(b['eps'],out=b['inv']);torch.mul(b['xf'],b['inv'],out=b['scaled']);value=b['scaled']
  if weight is not None:torch.mul(value,weight.float(),out=b['weighted']);value=b['weighted']
  if bias is not None:torch.add(value,bias.float(),out=b['biased']);value=b['biased']
  b['gf'].copy_(g);torch.sigmoid(b['gf'],out=b['sig']);torch.mul(value,b['sig'],out=b['product']);return b['product'].to(x.dtype)
 calls={'original_A':normal,'original_B':normal,'one_x_conversion':lambda:normal(True),'resident_workspace':resident};ref=normal().clone();checks={n:bool(torch.equal(fn(),ref)) for n,fn in calls.items()};assert all(checks.values()),checks
 row=dict(operator='norm',tokens=T,checks=checks,input_stride=list(x.stride()),gate_stride=list(g.stride()),workspace_setup_ms=setup_ms,workspace_bytes=sum(z.numel()*z.element_size() for z in workspace.values()),windows=[]);rec['rows'].append(row);save();windows(row,calls,lambda:None)
 del calls,x,g,workspace,ref
rec['complete']=True;rec['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();rec['torch_version']=torch.__version__;rec['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;rec['resident_memory']=[line for line in Path('/proc/self/status').read_text().splitlines() if line.startswith(('VmRSS:','VmHWM:'))];rec['runtime_libraries']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(s in line for s in ['libgomp','libiomp','libjemalloc','libtcmalloc'])});save()
