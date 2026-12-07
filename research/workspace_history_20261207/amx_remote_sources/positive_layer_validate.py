"""Validate exact dense layer semantics and freeze full-layer oracles."""
from pathlib import Path
from balanced_affinity import configure,verify
cpus=configure(32)
import hashlib,json,types,torch
from complete_layer_impl import DenseLayer,reference,weights,error,H,D,ROOT,REPORT
assert Path('/.dockerenv').exists();torch.set_num_threads(32);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(ROOT/'.cache/torch_extensions/kda_system/kda_system.so'))
affinity=verify(32,cpus);w=weights();impl=DenseLayer(w);ref,source=reference(w);out=REPORT/'complete_layer';capture=json.loads((out/'positive_capture.json').read_text());dest=ROOT/'.cache/kda_trained/layer_oracles';dest.mkdir(exist_ok=True);rows=[];seed=None
for rec in capture['rows']:
 path=ROOT/rec['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256'];x=torch.load(path,weights_only=True);B=len(x['indices']);pool=torch.zeros(B+1,H,D,D);idx=x['indices'];cu=x['cu'];hidden=x['hidden'];cache=types.SimpleNamespace(conv_states=[None],recurrent_states=[None])
 refout,refblock=ref(hidden.unsqueeze(0),past_key_values=cache,block_residual=hidden.new_empty(len(hidden),0,hidden.shape[-1]),cu_seqlens=cu)
 refout=refout[0];gold={'hidden':hidden,'cu':cu,'indices':idx,'initial_state':torch.zeros(B,H,D,D),'initial_conv':None,'output':refout,'block':refblock,'state':cache.recurrent_states[0],'conv':cache.conv_states[0]}
 explicit=impl.forward(hidden,cu,pool,idx,oracle=True);semantics={'output':error(explicit[0],refout),'block':error(explicit[1],refblock),'state':error(pool[:B],gold['state']), 'conv': [error(a,b) for a,b in zip(explicit[2],gold['conv'])]};assert all(v['normalized_rms']==0 for v in [semantics['output'],semantics['block'],semantics['state']]+semantics['conv']),semantics
 checks={}
 for name,mode,c in [('policy',7,32),('materialized16',0,16),('materialized32',0,32),('materialized64',0,64),('simd',2,32)]:
  pool.zero_();z=impl.forward(hidden,cu,pool,idx,mode=mode,chunk=c);e={'output':error(z[0],refout),'state':error(pool[:B],gold['state']),'block':error(z[1],refblock)};assert all(v['finite'] and v['normalized_rms']<.02 for v in e.values()),(rec['name'],name,e);checks[name]=e
 if rec['name']=='chat_square':seed=gold
 path=dest/(rec['name']+'.pt');torch.save(gold,path);rows.append({'name':rec['name'],'scope':'Complete trained K3 layer0 over fresh image-only projector features; all layer operations included','lengths':rec['lengths'],'sizes':rec['sizes'],'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_input_sha256':rec['sha256'],'explicit_vs_upstream':semantics,'kernel_checks':checks});print('COMPLETE LAYER VALIDATED',rec['name'],checks,flush=True)
result={'complete':True,'rows':rows,'reference':source,'affinity_before':affinity,'affinity_after':verify(32,cpus),'weights_bytes':sum(v.numel()*v.element_size() for v in w.values()),'weights_parameter_count':sum(v.numel() for v in w.values()),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'impl_sha256':hashlib.sha256((ROOT/'research/kda_system/complete_layer_impl.py').read_bytes()).hexdigest(),'scope':'One genuine trained dense decoder layer0. Other 92 layers, text embedding, delimiter positions, final norm and lm_head absent. No complete model quality or SLO claim.'};(out/'positive_validation.json').write_text(json.dumps(result,indent=2)+'\n');print('ALL COMPLETE LAYER VALIDATION PASSED',flush=True)
