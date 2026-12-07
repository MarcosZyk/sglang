"""Allocation/layout diagnosis of the actual CPU compatibility equations.
Docker only; quiesce project standby services and hold pipeline lock externally.
Synthetic values, actual Kimi A3B channel counts; never a model quality/E2E result.
"""
from pathlib import Path
import argparse,os,json,time,resource,statistics,hashlib,datetime
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,default=64);p.add_argument('--tokens',type=int,default=2048);p.add_argument('--out',required=True);a=p.parse_args()
from balanced_affinity_causal import configure,verify
cpus=configure(a.cores);os.environ.pop('OMP_WAIT_POLICY',None)
import torch
import torch.nn.functional as F
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20261109)
affinity=verify(a.cores,cpus);O=Path(a.out);assert not O.exists()
rec=dict(complete=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=a.cores,tokens=a.tokens,affinity=affinity,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch_version=torch.__version__,mkldnn_available=torch.backends.mkldnn.is_available(),mkldnn_enabled=torch.backends.mkldnn.enabled,LD_PRELOAD=os.environ.get('LD_PRELOAD'),rows=[],scope='Actual A3B packed QKV width12288, width4 FP32 depthwise conv; norm32 heads/D128. Synthetic values. Original formulas and per-statement clocks; clocks and stats are diagnostic, not optimized timings. No AMX core changed. Layout interventions keep values constant.')
def save():O.write_text(json.dumps(rec,indent=2)+'\n')
def usage():return resource.getrusage(resource.RUSAGE_SELF)
def stat(name,fn):
 u=usage();s=[int(z) for z in Path('/proc/thread-self/schedstat').read_text().split()];cpu=time.thread_time_ns();t=time.perf_counter_ns();result=fn();end=time.perf_counter_ns();cpu1=time.thread_time_ns();v=usage();s1=[int(z) for z in Path('/proc/thread-self/schedstat').read_text().split()]
 rec['rows'].append(dict(phase=name,wall_ms=(end-t)/1e6,caller_cpu_ms=(cpu1-cpu)/1e6,process_user_ms=(v.ru_utime-u.ru_utime)*1000,process_system_ms=(v.ru_stime-u.ru_stime)*1000,minor_faults=v.ru_minflt-u.ru_minflt,major_faults=v.ru_majflt-u.ru_majflt,runqueue_ms=(s1[1]-s[1])/1e6));return result
C,W,T=12288,4,a.tokens
# The actual fused low-rank QKV/beta/f_a/g_a projection has width12576.
parent=torch.randn(T,C+32+256,dtype=torch.bfloat16);x=parent[:,:C].T
w=torch.randn(C,W,dtype=torch.float32)*0.1;history=torch.zeros(C,W-1)
rec['shapes']=dict(conv_x=list(x.shape),conv_stride=list(x.stride()),weight=list(w.shape),history=list(history.shape));save()
for rep in range(3):
 result=stat(f'conv_r{rep}_result_allocate',lambda:torch.empty_like(x))
 xf=stat(f'conv_r{rep}_x_float',lambda:x.float())
 ext=stat(f'conv_r{rep}_cat',lambda:torch.cat((history,xf),dim=1))
 y=stat(f'conv_r{rep}_F_conv1d',lambda:F.conv1d(ext.unsqueeze(0),w.unsqueeze(1),groups=C).squeeze(0))
 active=stat(f'conv_r{rep}_silu',lambda:F.silu(y))
 bf=stat(f'conv_r{rep}_cast_bf16',lambda:active.to(x.dtype))
 stat(f'conv_r{rep}_result_copy',lambda:result.copy_(bf));rec['shapes']['conv_result_stride']=list(result.stride());save()
 # Drop all output/temporary references before next call, as original return owns result only.
 del result,xf,ext,y,active,bf
# Backend choice and physical layout are independent controls of convolution arithmetic.
ext=torch.cat((history,x.float()),dim=1);ref=F.conv1d(ext.unsqueeze(0),w.unsqueeze(1),groups=C).squeeze(0)
for enabled in [True,False,True]:
 with torch.backends.mkldnn.flags(enabled=enabled):
  got=stat('conv_backend_'+str(enabled),lambda:F.conv1d(ext.unsqueeze(0),w.unsqueeze(1),groups=C).squeeze(0))
  rec.setdefault('conv_backend_checks',[]).append(dict(enabled=enabled,bitwise=bool(torch.equal(got,ref)),max_abs=float((got-ref).abs().max())))
 save();del got
# Capture ATen routing/allocation summaries outside the performance windows.
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True,record_shapes=True) as prof:
 F.conv1d(ext.unsqueeze(0),w.unsqueeze(1),groups=C)
rec['conv_profiler']=[dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,self_memory_bytes=e.self_cpu_memory_usage,cpu_memory_bytes=e.cpu_memory_usage,input_shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True)];del ext,ref
H,D=32,128
z=torch.randn(1,T,H,D,dtype=torch.bfloat16);g=torch.randn(T,H,D,dtype=torch.bfloat16);weight=torch.randn(D,dtype=torch.float32)
for rep in range(3):
 xf=stat(f'norm_r{rep}_x_float_first',lambda:z.float())
 xf2=stat(f'norm_r{rep}_x_float_second',lambda:z.float())
 sq=stat(f'norm_r{rep}_square',lambda:xf2.square());mean=stat(f'norm_r{rep}_mean',lambda:sq.mean(-1,keepdim=True))
 eps=stat(f'norm_r{rep}_epsilon',lambda:mean+1e-5);inv=stat(f'norm_r{rep}_rsqrt',lambda:torch.rsqrt(eps));normalized=stat(f'norm_r{rep}_scale',lambda:xf*inv)
 weighted=stat(f'norm_r{rep}_weight',lambda:normalized*weight.float())
 gf=stat(f'norm_r{rep}_g_float',lambda:g.float());sig=stat(f'norm_r{rep}_sigmoid',lambda:gf.sigmoid());product=stat(f'norm_r{rep}_gate_multiply',lambda:weighted*sig);out=stat(f'norm_r{rep}_cast_bf16',lambda:product.to(z.dtype));save()
 del xf,xf2,sq,mean,eps,inv,normalized,weighted,gf,sig,product,out
rec['complete']=True;rec['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
print('BRIDGE PROBE',a.cores,a.tokens,'complete',flush=True)
for stem in ['conv_','norm_']:
 for suffix in sorted({r['phase'].split('_',2)[2] for r in rec['rows'] if r['phase'].startswith(stem+'r')}):
  rs=[r for r in rec['rows'] if r['phase'].startswith(stem+'r') and r['phase'].split('_',2)[2]==suffix]
  print(stem+suffix,'wall_ms',round(statistics.median(r['wall_ms'] for r in rs),3),'faults',statistics.median(r['minor_faults'] for r in rs),'system_ms',round(statistics.median(r['process_system_ms'] for r in rs),3),flush=True)
print('ROUTING',[(r['name'],r['count'],r['self_memory_bytes']) for r in rec['conv_profiler'] if any(s in r['name'] for s in ['conv','empty','mkldnn','copy'])],flush=True)
