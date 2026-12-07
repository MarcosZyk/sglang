"""Capture trained projector hidden states; existing native traces are immutable."""
from pathlib import Path
from balanced_affinity import configure, verify
cpus=configure(32)
import hashlib,json,sys,torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
root=Path('/workspace');r=root/'reports/kda_system';assets=r/'assets';dest=root/'.cache/kda_trained';out=r/'complete_layer';out.mkdir(exist_ok=True)
torch.set_num_threads(32);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
affinity=verify(32,cpus)
sys.path.insert(0,str(assets.parent))
from assets.kimi_k3_vision_processing import KimiK3VisionProcessor
from assets.configuration_kimi_k3 import KimiK3VisionConfig
from assets import vision_cpu_reference as vision
config=json.loads((assets/'config.json').read_text());cfg=KimiK3VisionConfig(**config['vision_config']);cfg._attn_implementation='eager'
def cpu_attention(q,k,v,q_cu_seqlens=None,**kwargs):
 return torch.cat([F.scaled_dot_product_attention(q[lo:hi].transpose(0,1).unsqueeze(0),k[lo:hi].transpose(0,1).unsqueeze(0),v[lo:hi].transpose(0,1).unsqueeze(0),dropout_p=0.,is_causal=False)[0].transpose(0,1).reshape(hi-lo,-1) for lo,hi in zip(q_cu_seqlens[:-1].tolist(),q_cu_seqlens[1:].tolist())])
vision.VL_VISION_ATTENTION_FUNCTIONS['eager']=cpu_attention
model=vision.MoonViT3dPretrainedModel(vision.VisionTowerConfig(cfg)).to(torch.bfloat16).eval()
w=load_file(str(dest/'model-00096-of-000096.selected.safetensors'));model.load_state_dict({k.removeprefix('vision_tower.'):v for k,v in w.items()},strict=True);del w
projector=vision.PatchMergerMLPV2(vision.ProjectorConfig(cfg)).to(torch.bfloat16).eval()
w=load_file(str(dest/'model-00095-of-000096.selected.safetensors'));projector.load_state_dict({k.removeprefix('mm_projector.'):v for k,v in w.items()},strict=True);del w
w=load_file(str(dest/'model-00001-of-000096.selected.safetensors'));w={k.removeprefix('language_model.model.layers.0.'):v for k,v in w.items()}
processor=KimiK3VisionProcessor(media_proc_cfg=json.loads((assets/'preprocessor.txt').read_text())['media_proc_cfg'])
manifest=json.loads((r/'native_traces.json').read_text());rows=[];save_dir=dest/'layer_inputs';save_dir.mkdir(exist_ok=True)
for row in manifest['rows']:
 if row['name'] not in ['chat_square','large_observation','ragged_batch']:continue
 media=[]
 for image in row['images']:
  p=root/image['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==image['sha256'];media.append({'type':'image','image':Image.open(p).convert('RGB')})
 inp=processor.preprocess(media,return_tensors='pt');hidden=torch.cat(projector(model(inp['pixel_values'].to(torch.bfloat16),inp['grid_thws'])))
 eps=config['text_config']['rms_norm_eps'];norm=hidden.float()*torch.rsqrt(hidden.float().square().mean(-1,keepdim=True)+eps);norm=(norm.to(hidden.dtype)*w['input_layernorm.weight']).to(hidden.dtype)
 old=root/row['trace_path'];assert hashlib.sha256(old.read_bytes()).hexdigest()==row['trace_sha256'];x=torch.load(old,weights_only=True);H,D=96,128;cu=x['cu']
 def linear(value,key):return F.linear(value,w['self_attn.'+key+'.weight'])
 def conv(value,key):
  weight=w['self_attn.'+key+'_conv1d.weight'].float();parts=[]
  for lo,hi in zip(cu[:-1].tolist(),cu[1:].tolist()):
   y=F.conv1d(F.pad(value[lo:hi].float().T.unsqueeze(0),(3,0)),weight,groups=H*D);parts.append(F.silu(y).squeeze(0).T.to(torch.bfloat16))
  return torch.cat(parts).reshape(-1,H,D)
 def comparison(a,b):
  d=a.float()-b.float();return {'bitwise':bool(torch.equal(a,b)),'normalized_rms':float(d.square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))}
 checks={k:comparison(conv(linear(norm,k+'_proj'),k),x[k]) for k in ['q','k','v']}
 raw=linear(linear(norm,'f_a_proj'),'f_b_proj').reshape(-1,H,D);g=config['text_config']['linear_attn_config']['gate_lower_bound']*(w['self_attn.A_log'][:H].reshape(1,H,1).exp()*(raw.float()+w['self_attn.dt_bias'].reshape(1,H,D))).sigmoid()
 checks['g']=comparison(g,x['g']);checks['beta']=comparison(linear(norm,'b_proj').float().sigmoid(),x['beta']);print('RECAPTURE NUMERICS',row['name'],checks,flush=True);assert bool(hidden.isfinite().all()); # Original-trace differences are diagnostic, not kernel validation.
 path=save_dir/(row['name']+'.pt');torch.save({'hidden':hidden,'cu':cu,'indices':x['indices']},path)
 rows.append({'name':row['name'],'sizes':row['sizes'],'lengths':row['lengths'],'path':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'native_trace_path':row['trace_path'],'native_trace_sha256':row['trace_sha256'],'original_input_comparison':checks})
 print('TRAINED COMPLETE-LAYER INPUT',row['name'],checks,flush=True)
(out/'capture.json').write_text(json.dumps({'complete':True,'rows':rows,'affinity':affinity,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'All 27 trained vision layers and projector evaluated for three deterministic image-only workloads. New 32-worker libgomp capture; historical traces are a diagnostic comparison only, not the oracle. Full-layer kernels validate against an independently recomputed FP64 recurrence on these new inputs. No text delimiter or model output quality.'},indent=2)+'\n')
