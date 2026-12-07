"""Verify actual module integration and output ownership before model timing."""
from pathlib import Path
import os,json,hashlib
assert Path('/.dockerenv').exists();os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
R=Path('/workspace');D=R/'reports/kda_system/bridge_diagnosis_20261109';import sys
sys.path.insert(0,str(R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis'));import fp32_conv
fp32_conv.install()
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
original=FusedRMSNormGated.forward
def eager(self,x,g,*args,**kwargs):
 y=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)
 if self.weight is not None:y=y*self.weight.float()
 if self.bias is not None:y=y+self.bias.float()
 return (y*g.float().sigmoid()).to(x.dtype)
FusedRMSNormGated.forward=eager
import resident_bridge_v3 as resident_bridge
resident_bridge.install()
from sglang.srt.layers.attention.linear import kda_backend
conv=torch.load(D/'capture/conv.pt',weights_only=True);norm=torch.load(D/'capture/norm.pt',weights_only=True);rows=[]
for T in [1,256,2048,17,256]:
 x=torch.empty_strided((conv['x'].shape[0],T),conv['x_stride'],dtype=torch.bfloat16);x.copy_(conv['x'][:,:T]);state=conv['conv_states'].clone();initial=state.clone();has=conv['has_initial_state'].clone();args=(x,conv['weight'],conv['bias'],conv['activation'],state,has,conv['cache_indices'],torch.tensor([0,T],dtype=torch.int32),[T])
 resident_bridge.MODE='off';ref=fp32_conv.prefill(*args).clone();st=state.clone();state.copy_(initial);resident_bridge.MODE='conv_cm';out=kda_backend.causal_conv1d_fn(*args);assert torch.equal(out,ref) and torch.equal(state,st),(T,'conv fresh');saved=out.clone();has.fill_(True);out2=kda_backend.causal_conv1d_fn(*args);st2=state.clone();state.copy_(st);ref2=fp32_conv.prefill(*args);assert torch.equal(out2,ref2) and torch.equal(state,st2),(T,'continued');assert torch.equal(out,saved) and out.data_ptr()!=out2.data_ptr(),(T,'output ownership')
 z=norm['x'][:,:T].contiguous();g=norm['g'][:T].contiguous();module=FusedRMSNormGated(128,eps=norm['eps'],activation='sigmoid');module.weight.data.copy_(norm['weight']);ref=eager(module,z,g);resident_bridge.MODE='both_cm_adaptive';got=module(z,g);assert torch.equal(got,ref),(T,'norm');saved=got.clone();another=module(z,g+1);assert torch.equal(got,saved) and got.data_ptr()!=another.data_ptr(),(T,'norm ownership')
 rows.append(dict(tokens=T,conv_fresh_and_continued_bitwise=True,conv_state_bitwise=True,norm_bitwise=True,outputs_remain_owned_after_next_call=True))
assert all(len(v)<=3 for v in resident_bridge.LOCAL.pools.values());report=dict(complete=True,rows=rows,cache_bound_shapes_per_operator=3,source_sha256=hashlib.sha256((R/'research/kda_system/resident_bridge_v3.py').read_bytes()).hexdigest(),scope='Actual captured inputs including decode, shape switches/cache eviction, nonzero continuation state and live-returned-output ownership. Integration module tested without altering accepted original code.')
(D/'resident_v3_module_validation.json').write_text(json.dumps(report,indent=2)+'\n');print('RESIDENT MODULE VALIDATION PASS',len(rows),flush=True)
