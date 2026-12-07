"""Pinned trained vision -> projector -> layer-0 KDA input traces, CPU only.
Image-only subgraph with zero conv/recurrent prefix; no text or complete decoder.
"""
from pathlib import Path
import os,sys,json,time,hashlib,importlib.util,types,math
assert Path('/.dockerenv').exists()
os.sched_setaffinity(0,range(32,48));os.environ['OMP_NUM_THREADS']='16'
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from safetensors.torch import load_file
torch.set_num_threads(16);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
r=Path('/workspace/reports/kda_system');assets=r/'assets';dest=Path('/workspace/.cache/kda_trained');trace=dest/'traces';trace.mkdir(exist_ok=True);images=r/'images';images.mkdir(exist_ok=True)
(assets/'__init__.py').touch();sys.path.insert(0,str(assets.parent));from assets.kimi_k3_vision_processing import KimiK3VisionProcessor
# Execute the pinned reference vision code, dropping the unrelated GPU decoder import.
source=(assets/'modeling_kimi_k3.py').read_text();modified=source.replace('from .modeling_kimi_linear import KimiLinearForCausalLM','')
(assets/'vision_cpu_reference.py').write_text(modified)
from assets import vision_cpu_reference as vision
from assets.configuration_kimi_k3 import KimiK3VisionConfig
config=json.loads((assets/'config.json').read_text());cfg=KimiK3VisionConfig(**config['vision_config']);cfg._attn_implementation='eager';cfg2=vision.VisionTowerConfig(cfg)
# Per-image CPU SDPA is mathematically the same bidirectional attention; avoids
# allocating a mask and score matrix covering unrelated images. No GPU comparison.
def cpu_attention(q,k,v,q_cu_seqlens=None,k_cu_seqlens=None,**kwargs):
 out=[]
 for lo,hi in zip(q_cu_seqlens[:-1].tolist(),q_cu_seqlens[1:].tolist()):
  out.append(F.scaled_dot_product_attention(q[lo:hi].transpose(0,1).unsqueeze(0),k[lo:hi].transpose(0,1).unsqueeze(0),v[lo:hi].transpose(0,1).unsqueeze(0),dropout_p=0.,is_causal=False)[0].transpose(0,1).reshape(hi-lo,-1))
 return torch.cat(out)
torch.manual_seed(517);q0=torch.randn(32,12,128,dtype=torch.bfloat16);k0=torch.randn_like(q0);v0=torch.randn_like(q0);cu0=torch.tensor([0,12,32],dtype=torch.int32);e0=vision.eager_attention(q0,k0,v0,cu0,cu0);s0=cpu_attention(q0,k0,v0,cu0,cu0)
def error(x,y):
 d=x.double()-y.double();return {'normalized_rms':float(d.square().mean().sqrt()/y.double().square().mean().sqrt().clamp_min(1e-12)),'max_abs':float(d.abs().max()),'finite':bool(x.isfinite().all())}
attncheck=error(s0,e0);assert attncheck['normalized_rms']<.01
vision.VL_VISION_ATTENTION_FUNCTIONS['eager']=cpu_attention
model=vision.MoonViT3dPretrainedModel(cfg2).to(torch.bfloat16).eval();weights=load_file(str(dest/'model-00096-of-000096.selected.safetensors'));model.load_state_dict({k.removeprefix('vision_tower.'):v for k,v in weights.items()},strict=True);del weights
pcfg=vision.ProjectorConfig(cfg);projector=vision.PatchMergerMLPV2(pcfg).to(torch.bfloat16).eval();weights=load_file(str(dest/'model-00095-of-000096.selected.safetensors'));projector.load_state_dict({k.removeprefix('mm_projector.'):v for k,v in weights.items()},strict=True);del weights
lw=load_file(str(dest/'model-00001-of-000096.selected.safetensors'));w={k.removeprefix('language_model.model.layers.0.'):v for k,v in lw.items()};H=96;D=128;processor=KimiK3VisionProcessor(media_proc_cfg=json.loads((assets/'preprocessor.txt').read_text())['media_proc_cfg']);rows=[]
cases=[('chat_square',[(448,448)]),('chat_document',[(448,672)]),('large_observation',[(896,896)]),('panorama',[(1344,448)]),('two_images_one_request',[(448,448),(448,448)]),('ragged_batch',[(224,224),(448,672)]),('four_requests',[(448,448)]*4)]
# Freeze native geometries before recording performance; benchmark uses new processes.
(r/'native_plan.json').write_text(json.dumps({'cases':cases,'threads':[16,64],'replicates':3,'scope':'Image-only trained subgraph; ragged/four_requests have independent recurrent streams, other multiple images share one stream','frozen_before_timing':True},indent=2)+'\n')
for ordinal,(name,sizes) in enumerate(cases):
 media=[];paths=[]
 for i,(width,height) in enumerate(sizes):
  im=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(im);draw.rectangle((0,0,width,min(70,height//5)),fill=(32,48,68));draw.text((12,12),f'Observation {ordinal} / Panel {i}',fill='white')
  for line in range(1,max(3,height//35)):
   y=70+line*28
   draw.text((12,y),f'{line:02d}  Task status: {"complete" if line%3==0 else "pending"}  Count {ordinal*13+line}',fill=(10,25,40));draw.rectangle((width//2,y,width-15,y+8),fill=(80+line%120,150,200))
  p=images/f'{name}_{i}.png';im.save(p);paths.append({'path':str(p.relative_to('/workspace')),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()});media.append({'type':'image','image':im})
 start=time.monotonic();inputs=processor.preprocess(media,return_tensors='pt');pre_ms=(time.monotonic()-start)*1000
 start=time.monotonic();features=model(inputs['pixel_values'].to(torch.bfloat16),inputs['grid_thws']);vision_ms=(time.monotonic()-start)*1000
 start=time.monotonic();features=projector(features);project_ms=(time.monotonic()-start)*1000;counts=[x.shape[0] for x in features];independent=name in ['ragged_batch','four_requests'];lengths=counts if independent else [sum(counts)];cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);hidden=torch.cat(features)
 start=time.monotonic();norm=hidden.float()*torch.rsqrt(hidden.float().square().mean(-1,keepdim=True)+config['text_config']['rms_norm_eps']);norm=(norm.to(hidden.dtype)*w['input_layernorm.weight']).to(hidden.dtype)
 def linear(x,key):return F.linear(x,w['self_attn.'+key+'.weight'])
 def conv(x,key):
  weight=w['self_attn.'+key+'_conv1d.weight'].float();parts=[]
  for lo,hi in zip(cu[:-1].tolist(),cu[1:].tolist()):
   # SGLang conv weights FP32; input/output BF16, separate zero prefix per stream.
   y=F.conv1d(F.pad(x[lo:hi].float().T.unsqueeze(0),(3,0)),weight,groups=H*D);parts.append(F.silu(y).squeeze(0).T.to(torch.bfloat16))
  return torch.cat(parts).reshape(-1,H,D)
 q=conv(linear(norm,'q_proj'),'q');k=conv(linear(norm,'k_proj'),'k');v=conv(linear(norm,'v_proj'),'v');raw=linear(linear(norm,'f_a_proj'),'f_b_proj').reshape(-1,H,D);beta=linear(norm,'b_proj').float().sigmoid();A=w['self_attn.A_log'][:H].reshape(1,H,1).exp();gate=config['text_config']['linear_attn_config']['gate_lower_bound']*(A*(raw.float()+w['self_attn.dt_bias'].reshape(1,H,D))).sigmoid();output_gate=linear(norm,'g_proj').reshape(-1,H,D);prepare_ms=(time.monotonic()-start)*1000
 # Independent FP64 recurrent oracle also supplies real delta-stage operands.
 qn=q.double()/(q.double().square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(D);kn=k.double()/(k.double().square().sum(-1,keepdim=True)+1e-6).sqrt();alpha=gate.double().exp();delta=torch.empty_like(qn);reference=torch.empty_like(qn);states=torch.zeros(len(lengths),H,D,D,dtype=torch.double)
 for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
  s=states[n]
  for t in range(lo,hi):
   s*=alpha[t][:,None,:];d=beta[t].double()[:,None]*(v[t].double()-torch.einsum('hvk,hk->hv',s,kn[t]));delta[t]=d;s+=d[:,:,None]*kn[t][:,None,:];reference[t]=torch.einsum('hvk,hk->hv',s,qn[t])
 idx=torch.arange(len(lengths),dtype=torch.int32);pool=torch.zeros(len(lengths)+1,H,D,D);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');out,final=torch.ops.kda_system.forward(q,k,v,gate.contiguous(),beta.contiguous(),pool,idx,cu,32,7);quality={'core_output':error(out,reference),'core_state':error(final[:len(lengths)],states)}
 def output_projection(o):
  x=o.float()*torch.rsqrt(o.float().square().mean(-1,keepdim=True)+config['text_config']['rms_norm_eps']);x=x*w['self_attn.o_norm.weight'];x=x*output_gate.float().sigmoid();return linear(x.to(torch.bfloat16).reshape(-1,H*D),'o_proj')
 start=time.monotonic();projected=output_projection(out);output_ms=(time.monotonic()-start)*1000;quality['projected_attention_output']=error(projected,output_projection(reference.to(torch.bfloat16)))
 assert all(x['finite'] and x['normalized_rms']<.02 for x in quality.values()),(name,quality)
 payload={'q':q,'k':k,'v':v,'g':gate.contiguous(),'beta':beta.contiguous(),'cu':cu,'indices':idx,'normalized_k':kn.float().contiguous(),'alpha':alpha.float().contiguous(),'delta':delta.float().contiguous(),'oracle_output':reference.float(),'oracle_state':states.float()};path=trace/(name+'.pt');torch.save(payload,path)
 row={'name':name,'sizes':sizes,'image_tokens':counts,'lengths':lengths,'grid_thws':inputs['grid_thws'].tolist(),'pixels_shape':list(inputs['pixel_values'].shape),'images':paths,'trace_path':str(path.relative_to('/workspace')),'trace_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'quality':quality,'diagnostic_ms':{'processor':pre_ms,'vision_27_layers':vision_ms,'projector':project_ms,'layer0_qkv_conv_gate':prepare_ms,'layer0_output_norm_projection':output_ms},'gate':{'min':float(gate.min()),'max':float(gate.max()),'mean':float(gate.mean())}};rows.append(row);print(name,counts,quality,flush=True)
 (r/'native_traces.json').write_text(json.dumps({'complete':False,'rows':rows,'attention_backend_check':attncheck},indent=2)+'\n')
result={'complete':True,'rows':rows,'attention_backend_check':attncheck,'checkpoint_revision':'f831ab66814297da540d832a5235f8e904f29d06','vision_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'cpu_vision_source_sha256':hashlib.sha256(modified.encode()).hexdigest(),'A_log_loader':'First 96 entries of checkpoint [128], matching SGLang kimi_k3.py:1727-1750 at operational release','scope':'Trained image-only vision/projector/layer-0 attention subgraph, zero prefix, deterministic test images. No MLP, other decoder layers, textual prompt, answers, generation quality or serving SLO. Preparation timings are single diagnostic samples.'}
(r/'native_traces.json').write_text(json.dumps(result,indent=2)+'\n');print('Native traces complete',flush=True)
