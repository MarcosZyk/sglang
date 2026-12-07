"""Actual K3 dense decoder layer0, and an independent pinned Python reference.
Reference retains upstream DecoderLayer/MLP/DeltaAttention methods; GPU-only
short convolution, RMS gate and KDA are replaced with explicit CPU equations.
This is a layer harness, not the SGLang scheduler or a complete K3 model.
"""
from pathlib import Path
import ast, hashlib, json, math, sys, types
import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange
from safetensors.torch import load_file
ROOT=Path('/workspace');REPORT=ROOT/'reports/kda_system';H,D=96,128
CONFIG=json.loads((REPORT/'assets/config.json').read_text())['text_config'];EPS=CONFIG['rms_norm_eps']
def error(a,b):
 d=a.float()-b.float();return {'finite':bool(a.isfinite().all()),'normalized_rms':float(d.square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12)),'max_abs':float(d.abs().max())}
def weights():
 receipt=json.loads((REPORT/'complete_layer/weights.json').read_text());assert receipt['complete']
 w=load_file(str(ROOT/'.cache/kda_trained/model-00001-of-000096.selected.safetensors'));w.update(load_file(str(ROOT/receipt['path'])))
 w={k.removeprefix('language_model.model.layers.0.'):v for k,v in w.items()};w['self_attn.A_log']=w['self_attn.A_log'][:H].contiguous();return w

def fp64_kda(q,k,v,g,beta,initial,cu):
 # Use one host thread inside a validation oracle, restore before any benchmark.
 previous=torch.get_num_threads();torch.set_num_threads(1)
 try:
  q=q.double();k=k.double();q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(D);k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt();alpha=g.double().exp();s=initial.double().clone();o=torch.empty_like(q)
  for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
   for t in range(lo,hi):
    s[n]*=alpha[t][:,None,:];delta=beta[t].double()[:,None]*(v[t].double()-torch.einsum('hvk,hk->hv',s[n],k[t]));s[n]+=delta[:,:,None]*k[t][:,None,:];o[t]=torch.einsum('hvk,hk->hv',s[n],q[t])
  return o.to(torch.bfloat16),s.float()
 finally:torch.set_num_threads(previous)

class DenseLayer:
 def __init__(self,w):
  self.w=w;self.mlp_gate_up_weight_packed=None;self.mlp_gate_up_backend='torch_bf16_linear'
  gate=w['mlp.gate_proj.weight'];up=w['mlp.up_proj.weight']
  if gate.device.type=='cpu' and gate.dtype==up.dtype==torch.bfloat16:
   from sglang.srt.utils import cpu_has_amx_support
   if cpu_has_amx_support():
    import sgl_kernel
    from sglang.srt.layers.amx_utils import dim_is_supported
    merged=torch.cat((gate,up),dim=0)
    if dim_is_supported(merged):
     self.mlp_gate_up_weight_packed=torch.ops.sgl_kernel.convert_weight_packed(merged)
     self.mlp_gate_up_backend='sglang_amx_prepacked_gate_up'
 def mlp_gate_up(self,x):
  if self.mlp_gate_up_weight_packed is not None:
   return torch.ops.sgl_kernel.weight_packed_linear(x,self.mlp_gate_up_weight_packed,None,True)
  return torch.cat([F.linear(x,self.w['mlp.gate_proj.weight']),F.linear(x,self.w['mlp.up_proj.weight'])],dim=-1)
 def norm(self,x,key):
  z=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+EPS);return z.to(x.dtype)*self.w[key+'.weight']
 def conv(self,x,key,cu,cache):
  parts=[];states=[];weight=self.w['self_attn.'+key+'_conv1d.weight'].float()
  for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
   cur=x[lo:hi].float().T;previous=cache[n] if cache is not None else cur.new_zeros(H*D,3);joined=torch.cat([previous,cur],dim=1)
   z=F.conv1d(joined.unsqueeze(0),weight,groups=H*D);parts.append(F.silu(z)[0].T.to(torch.bfloat16));states.append(joined[:,-3:].clone())
  return torch.cat(parts).reshape(-1,H,D),torch.stack(states)
 def prepare(self,hidden,cu,cache):
  x=self.norm(hidden,'input_layernorm');w=self.w;values=[];new=[]
  for i,key in enumerate(['q','k','v']):
   value,state=self.conv(F.linear(x,w['self_attn.'+key+'_proj.weight']),key,cu,None if cache is None else cache[i]);values.append(value);new.append(state)
  raw=F.linear(F.linear(x,w['self_attn.f_a_proj.weight']),w['self_attn.f_b_proj.weight']).reshape(-1,H,D)
  g=CONFIG['linear_attn_config']['gate_lower_bound']*(w['self_attn.A_log'].reshape(1,H,1).exp()*(raw.float()+w['self_attn.dt_bias'].reshape(1,H,D))).sigmoid();beta=F.linear(x,w['self_attn.b_proj.weight']).float().sigmoid();gate=F.linear(x,w['self_attn.g_proj.weight']).reshape(-1,H,D)
  return (*values,g,beta,gate),new
 def finish(self,hidden,o,gate):
  w=self.w;z=o.float()*torch.rsqrt(o.float().square().mean(-1,keepdim=True)+EPS);z=(z*w['self_attn.o_norm.weight'].float()*gate.float().sigmoid()).to(torch.bfloat16);attn=F.linear(z.reshape(-1,H*D),w['self_attn.o_proj.weight'])
  # Layer0 starts a residual block: append input to empty block_residual,
  # reset prefix_sum to attention output, then mix [original input, prefix].
  v=torch.stack([hidden,attn],dim=1).float();k=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+EPS);scores=(k*(w['mlp_res_norm.weight'].float()*w['mlp_res_proj.weight'].squeeze(0).float())).sum(-1);mixed=torch.matmul(scores.softmax(-1).unsqueeze(1),v).squeeze(1).to(hidden.dtype);x=self.norm(mixed,'post_attention_layernorm')
  gu=self.mlp_gate_up(x);a,b=gu.chunk(2,dim=-1);a=a.float();b=b.float();situ_beta=CONFIG['activation_situ_beta'];linear_beta=CONFIG['activation_situ_linear_beta'];a=situ_beta*torch.tanh(a/situ_beta)*a.sigmoid();b=linear_beta*torch.tanh(b/linear_beta);mlp=F.linear((a*b).to(x.dtype),w['mlp.down_proj.weight']);return attn+mlp,hidden.unsqueeze(1)
 def forward(self,hidden,cu,pool,idx,cache=None,mode=7,chunk=32,oracle=False):
  (q,k,v,g,beta,gate),cache=self.prepare(hidden,cu,cache)
  if oracle:
   o,s=fp64_kda(q,k,v,g,beta,pool[idx.long()],cu);pool[idx.long()]=s
  else:o,_=torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,chunk,mode)
  out,block=self.finish(hidden,o,gate);return out,block,cache

class CPUShortConv(nn.Module):
 def __init__(self,hidden_size,kernel_size,activation):
  super().__init__();self.weight=nn.Parameter(torch.empty(hidden_size,1,kernel_size));assert kernel_size==4 and activation=='silu'
 def forward(self,x,cache=None,output_final_state=False,cu_seqlens=None):
  cu=cu_seqlens;parts=[];states=[]
  for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
   cur=x[0,lo:hi].float().T;previous=cur.new_zeros(H*D,3) if cache is None else cache[n];joined=torch.cat([previous,cur],dim=1);parts.append(F.silu(F.conv1d(joined.unsqueeze(0),self.weight.float(),groups=H*D))[0].T.to(x.dtype));states.append(joined[:,-3:].clone())
  return torch.cat(parts).unsqueeze(0),torch.stack(states) if output_final_state else None
class CPURMSGate(nn.Module):
 def __init__(self,dim,eps,activation):super().__init__();self.weight=nn.Parameter(torch.empty(dim));self.eps=eps;assert activation=='sigmoid'
 def forward(self,x,g):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)*self.weight.float()*g.float().sigmoid()).to(x.dtype)

def reference(w):
 source=REPORT/'assets/modeling_kimi_linear.py';tree=ast.parse(source.read_text());names=['SituAndMul','_get_situ_activation_params','KimiRMSNorm','KimiMLP','KimiDeltaAttention','KimiDecoderLayer','_apply_attn_res']
 nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names];assert len(nodes)==len(names)
 class NoAnnotations(ast.NodeTransformer):
  def visit_FunctionDef(self,n):
   n.returns=None
   for a in n.args.posonlyargs+n.args.args+n.args.kwonlyargs:a.annotation=None
   if n.args.vararg:n.args.vararg.annotation=None
   if n.args.kwarg:n.args.kwarg.annotation=None
   return self.generic_visit(n)
 module=NoAnnotations().visit(ast.Module(body=nodes,type_ignores=[]));ast.fix_missing_locations(module)
 def ref_kda(q,k,v,g,beta,A_log,dt_bias,initial_state=None,cu_seqlens=None,**kwargs):
  raw=g[0].float()+dt_bias.reshape(1,H,D);g=kwargs['lower_bound']*(A_log.reshape(1,H,1).exp()*raw).sigmoid();b=beta[0].sigmoid();initial=torch.zeros(len(cu_seqlens)-1,H,D,D) if initial_state is None else initial_state;o,s=fp64_kda(q[0],k[0],v[0],g,b,initial,cu_seqlens);return o.unsqueeze(0),s
 namespace={'torch':torch,'nn':nn,'F':F,'rearrange':rearrange,'FusedRMSNormGated':CPURMSGate,'ShortConvolution':CPUShortConv,'chunk_kda':ref_kda,'fused_recurrent_kda':ref_kda}
 exec(compile(module,str(source),'exec'),namespace)
 cfg=types.SimpleNamespace(**CONFIG);cfg.is_kda_layer=lambda i:True
 with torch.device('meta'):model=namespace['KimiDecoderLayer'](cfg,0)
 model.load_state_dict(w,strict=True,assign=True);model.eval()
 return model,{'upstream_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'verbatim_methods':names,'cpu_replacements':['short depthwise convolution','RMS output gate','independent FP64 KDA recurrence'],'A_log':'Pinned tensor has 128 entries; first 96 active heads retained'}
