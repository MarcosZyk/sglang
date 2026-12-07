"""Direct glibc mmap-versus-heap evidence at equal byte sizes, not cache inference."""
from pathlib import Path
import argparse,os,json,time,resource,ctypes,hashlib
assert Path('/.dockerenv').exists();p=argparse.ArgumentParser();p.add_argument('--rep',type=int,required=True);p.add_argument('--allocator',required=True);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/bridge_diagnosis_20261109/allocator_trim';plan=json.loads((O/'plan.json').read_text())
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h
from balanced_affinity_causal import configure,verify
cpus=configure(64);os.environ.pop('OMP_WAIT_POLICY',None)
import torch
import torch.nn.functional as F
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);aff=verify(64,cpus)
class Info(ctypes.Structure):_fields_=[(n,ctypes.c_size_t) for n in ['arena','ordblks','smblks','hblks','hblkhd','usmblks','fsmblks','uordblks','fordblks','keepcost']]
lib=ctypes.CDLL('libc.so.6');lib.mallinfo2.restype=Info
lib.gnu_get_libc_version.restype=ctypes.c_char_p
path=O/f'r{a.rep}_{a.allocator}.json';assert not path.exists();rec=dict(complete=False,rep=a.rep,allocator=a.allocator,affinity=aff,libc_version=lib.gnu_get_libc_version().decode(),MALLOC_MMAP_THRESHOLD_=os.environ.get('MALLOC_MMAP_THRESHOLD_'),allocations=[],norm_rows=[])
def save():path.write_text(json.dumps(rec,indent=2)+'\n')
def info():
 i=lib.mallinfo2();return {n:getattr(i,n) for n in ['hblks','hblkhd','uordblks','fordblks','arena']}
# Raising the adaptive threshold via increasing size is deliberately recorded;
# default32MiB+metadata allocations cannot be assumed to behave like smaller buffers.
for dtype,ts in [(torch.float32,[1024,2016,2047,2048,2049]),(torch.bfloat16,[4080,4095,4096,4097])]:
 for T in ts:
  for repeat in range(6):
   b=info();u=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns();out=torch.empty((T,32,128),dtype=dtype);out.zero_();elapsed=(time.perf_counter_ns()-t)/1e6;v=resource.getrusage(resource.RUSAGE_SELF);live=info();bytes_=out.numel()*out.element_size();del out;released=info()
   rec['allocations'].append(dict(dtype=str(dtype),tokens=T,bytes=bytes_,repeat=repeat,wall_ms=elapsed,minor_faults=v.ru_minflt-u.ru_minflt,major_faults=v.ru_majflt-u.ru_majflt,system_ms=(v.ru_stime-u.ru_stime)*1000,mmap_live_blocks_delta=live['hblks']-b['hblks'],mmap_live_bytes_delta=live['hblkhd']-b['hblkhd'],mmap_after_free_blocks_delta=released['hblks']-b['hblks'],mmap_after_free_bytes_delta=released['hblkhd']-b['hblkhd'],arena_live_bytes_delta=live['arena']-b['arena'],arena_after_free_bytes_delta=released['arena']-b['arena'],arena_freed_bytes=live['arena']-released['arena'],heap_free_after_free_bytes=released['fordblks']));save()
# Original, unmodified norm equation with captured real data below/at the cliff.
n=torch.load(R/'reports/kda_system/bridge_diagnosis_20261109/capture/norm.pt',weights_only=True)
for T in [2016,2047,2048]:
 x=n['x'][:,:T].contiguous();g=n['g'][:T].contiguous()
 def norm():
  value=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+n['eps']);value=value*n['weight'].float();return (value*g.float().sigmoid()).to(x.dtype)
 for repeat in range(7):
  u=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns();out=norm();elapsed=(time.perf_counter_ns()-t)/1e6;v=resource.getrusage(resource.RUSAGE_SELF);del out
  rec['norm_rows'].append(dict(tokens=T,fp32_matrix_bytes=T*32*128*4,repeat=repeat,wall_ms=elapsed,minor_faults=v.ru_minflt-u.ru_minflt,major_faults=v.ru_majflt-u.ru_majflt,system_ms=(v.ru_stime-u.ru_stime)*1000));save()
rec['complete']=True;save();print('ALLOCATOR CLIFF',a.rep,a.allocator,'complete',flush=True)
