"""Single-process diagnostic: three sequential full-layer phase boundaries."""
from pathlib import Path
import argparse
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);args=p.parse_args();cpus=configure(args.cores)
import hashlib,json,statistics,time,torch
from complete_layer_impl import DenseLayer,weights,error,H,D,ROOT,REPORT
assert Path('/.dockerenv').exists();torch.set_num_threads(args.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(ROOT/'.cache/torch_extensions/kda_system/kda_system.so'));affinity=verify(args.cores,cpus);impl=DenseLayer(weights());validation=json.loads((REPORT/'complete_layer/validation.json').read_text());rows=[]
for rec in validation['rows']:
 if rec['name'] not in ['chat_square','large_observation']:continue
 x=torch.load(ROOT/rec['path'],weights_only=True);B=len(x['indices']);pool=torch.zeros(B+1,H,D,D)
 pool[:B].copy_(x['initial_state']);z=impl.forward(x['hidden'],x['cu'],pool,x['indices'],cache=x['initial_conv']);assert error(z[0],x['output'])['normalized_rms']<.02
 windows=[]
 for win in range(7):
  pool[:B].copy_(x['initial_state']);t0=time.perf_counter_ns();(q,k,v,g,beta,gate),cache=impl.prepare(x['hidden'],x['cu'],x['initial_conv']);t1=time.perf_counter_ns();o,_=torch.ops.kda_system.forward(q,k,v,g,beta,pool,x['indices'],x['cu'],32,7);t2=time.perf_counter_ns();out,block=impl.finish(x['hidden'],o,gate);t3=time.perf_counter_ns();windows.append({'input_norm_QKV_conv_gates_ms':(t1-t0)/1e6,'KDA_core_ms':(t2-t1)/1e6,'output_norm_projection_residual_MLP_ms':(t3-t2)/1e6,'whole_split_layer_ms':(t3-t0)/1e6})
  assert error(out,x['output'])['normalized_rms']<.02
 row={'case':rec['name'],'lengths':rec['lengths'],'windows':windows,'component_medians_ms':{k:statistics.median(z[k] for z in windows) for k in windows[0]}};rows.append(row);print('LAYER PHASE DIAGNOSTIC',args.cores,row,flush=True)
(REPORT/'complete_layer'/f'profile_c{args.cores}.json').write_text(json.dumps({'complete':True,'cores':args.cores,'affinity':affinity,'rows':rows,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'One diagnostic process, seven full-layer windows split at three sequential operation boundaries. Not replicated speedup evidence, utilization or individual instruction traffic. Component medians are not additive estimates of other runs.'},indent=2)+'\n')
