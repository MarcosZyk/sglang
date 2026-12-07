from pathlib import Path
import os,argparse,json,subprocess,hashlib
assert Path('/.dockerenv').exists()
a=argparse.ArgumentParser();a.add_argument('--isa',required=True);args=a.parse_args();r=Path('/workspace/reports/kda_system')/('isa_'+args.isa);r.mkdir(exist_ok=True);os.chdir(r);os.sched_setaffinity(0,range(32,48));os.environ.update(ONEDNN_JIT_DUMP='1',DNNL_JIT_DUMP='1',ONEDNN_VERBOSE='1',OMP_NUM_THREADS='16')
if args.isa=='avx512':os.environ.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
import torch
torch.set_num_threads(16);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');torch.manual_seed(109);T=1024;H=96;k=torch.randn(T,H,128)*.1;delta=torch.randn_like(k)*.1;alpha=torch.rand_like(k);state=torch.zeros(1,H,128,128);idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,T],dtype=torch.int32);torch.ops.kda_system.update(k,delta,alpha,state,idx,cu,64,0);records=[]
for p in sorted(r.glob('*.bin')):
 raw=subprocess.check_output(['objdump','-D','-b','binary','-m','i386:x86-64',str(p)],text=True);out=p.with_suffix('.asm');out.write_text(raw);records.append({'path':str(p.relative_to('/workspace')),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'tdpbf16ps':raw.count('tdpbf16ps'),'vdpbf16ps':raw.count('vdpbf16ps')})
assert records,'No oneDNN JIT dumps'
assert sum(x['tdpbf16ps'] for x in records)>0 if args.isa=='default' else sum(x['tdpbf16ps'] for x in records)==0 and sum(x['vdpbf16ps'] for x in records)>0
(r/'probe.json').write_text(json.dumps({'complete':True,'isa':args.isa,'records':records,'scope':'Emitted instructions for new C64 fused state update; no utilization/traffic/FLOPS measurement'},indent=2)+'\n')
