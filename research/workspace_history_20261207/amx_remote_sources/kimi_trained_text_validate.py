"""Independent FP64 checks on actual trained-model text KDA inputs."""
from pathlib import Path
import os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
cpus=configure(32)
import hashlib,json,torch
from complete_layer_impl import fp64_kda,error
root=Path('/workspace');report=root/'reports/kimi_linear_e2e'
torch.set_num_threads(32);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_system','kda_optimality']:torch.ops.load_library(str(root/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(32,cpus);rows=[]
for path in sorted(report.glob('trained_text_layer0*.pt')):
 x=torch.load(path,weights_only=True);assert x['modality']=='text'
 # Independent small prefix from each ragged request preserves genuine gates,
 # initial state and activations; full-length correctness is checked by replay.
 takes=[min(129,int(hi-lo)) for lo,hi in zip(x['cu'][:-1],x['cu'][1:])]
 samples={key:torch.cat([x[key][int(lo):int(lo)+take] for lo,take in zip(x['cu'][:-1],takes)]) for key in ['q','k','v','g','beta']}
 cu=torch.tensor([0]+list(torch.tensor(takes).cumsum(0).tolist()),dtype=torch.int32)
 initial=x['pool'];idx=x['idx'];q,k,v,g,b=[samples[key] for key in ['q','k','v','g','beta']]
 expected,state=fp64_kda(q,k,v,g,b,initial,cu)
 checks={}
 for variant in ['baseline','optimized']:
  pool=initial.clone()
  if variant=='baseline':out,_=torch.ops.kda_system.forward(q,k,v,g,b,pool,idx,cu,32,7)
  else:out,_=torch.ops.kda_optimality.forward(q,k,v,g,b,pool,idx,cu,32,7,7)
  oe=error(out,expected);se=error(pool,state)
  assert oe['finite'] and se['finite'] and oe['normalized_rms']<.02 and se['normalized_rms']<.02,(path,variant,oe,se)
  checks[variant]=dict(output=oe,state=se)
 rows.append(dict(trace=path.name,lengths=takes,g_min=float(g.min()),g_max=float(g.max()),checks=checks,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
record=dict(complete=True,scope='Independent FP64 KDA recurrence on native trained-model pure-text QKV/gates; prefix samples per request, not full-model logit accuracy',affinity=affinity,cases=rows)
(report/'trained_text_validation.json').write_text(json.dumps(record,indent=2)+'\n')
print('PASS TRAINED PURE TEXT RECURRENCE',len(rows),'traces',flush=True)
