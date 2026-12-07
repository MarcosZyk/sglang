"""Independent full-sequence FP64 checks on selected trained K3 heads.
Includes image tokens and text/image transitions, beyond the capture prefix check.
"""
from pathlib import Path
import os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
cpus=configure(64)
import hashlib,json,torch
from servegen_native import ROOT,OUT,LayerRuntime,H,D,error
from complete_layer_impl import fp64_kda
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);affinity=verify(64,cpus);runtime=LayerRuntime();cap=json.loads((OUT/'native_capture.json').read_text());assert cap['complete'];rows=[];selected_heads=[0,47,95]
for r in cap['rows']:
 if r['kind']!='quantile':continue
 path=ROOT/r['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'];x=torch.load(path,weights_only=True);hidden=x['hidden'];cu=x['cu'];idx=x['indices'];(q,k,v,g,beta,gate),cache=runtime.impl.prepare(hidden,cu,None);pool=torch.zeros(2,H,D,D)
 actual,_=torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,32,7,7);state=pool.clone();ref,rs=fp64_kda(q[:,selected_heads],k[:,selected_heads],v[:,selected_heads],g[:,selected_heads],beta[:,selected_heads],torch.zeros(1,3,D,D),cu)
 checks=dict(full_sequence_selected_heads_output=error(actual[:,selected_heads],ref),full_sequence_selected_heads_state=error(state[:1,selected_heads],rs),untouched=bool(pool[1].count_nonzero()==0))
 if r['name']=='mixed_p50':
  pool.zero_();left=torch.tensor([0,17],dtype=torch.int32);right=torch.tensor([0,len(hidden)-17],dtype=torch.int32);first=runtime.forward(hidden[:17],left,pool,idx,optimized=True);second=runtime.forward(hidden[17:],right,pool,idx,optimized=True,cache=first[2]);split_output=torch.cat([first[0],second[0]]);split_state=pool.clone();pool.zero_();whole=runtime.forward(hidden,cu,pool,idx,optimized=True);checks['complete_layer_continuation']=error(split_output,whole[0]);checks['continuation_state']=error(split_state,pool);checks['continuation_convolution_cache']=error(torch.stack(second[2]),torch.stack(whole[2]))
 assert checks['untouched'] and all(c['finite'] and c['normalized_rms']<.02 for c in checks.values() if isinstance(c,dict)),(r['name'],checks)
 rows.append(dict(name=r['name'],tokens=len(hidden),selected_heads=selected_heads,checks=checks));record=dict(complete=False,rows=rows,affinity=affinity,capture_sha256=hashlib.sha256((OUT/'native_capture.json').read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Independent FP64 recurrence on three prespecified heads through every text/image token and final state. Complete trained mixed layer continuation at token17. All-head full-layer comparison is in separate fresh-process worker. No full-model answer-quality proof.')
 (OUT/'native_validation.json').write_text(json.dumps(record,indent=2)+'\n');print('NATIVE MIXED VALIDATED',r['name'],checks,flush=True)
record['complete']=True;(OUT/'native_validation.json').write_text(json.dumps(record,indent=2)+'\n')
