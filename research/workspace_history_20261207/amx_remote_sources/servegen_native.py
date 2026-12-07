"""Trained K3 native image/text front end and complete layer0 boundary."""
from pathlib import Path
import ast,hashlib,io,json,sys,time,types
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from complete_layer_impl import DenseLayer,weights,H,D,error
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation';ASSETS=ROOT/'reports/kda_system/assets';CACHE=ROOT/'.cache/servegen_evaluation'
def stamp():return time.perf_counter_ns()
def elapsed(start):return (stamp()-start)/1e6
class NativeFrontend:
 def __init__(self):
  sys.path.insert(0,str(ASSETS.parent))
  from assets.kimi_k3_vision_processing import KimiK3VisionProcessor
  from assets.configuration_kimi_k3 import KimiK3VisionConfig
  from assets import vision_cpu_reference as vision
  config=json.loads((ASSETS/'config.json').read_text());cfg=KimiK3VisionConfig(**config['vision_config']);cfg._attn_implementation='eager'
  def attention(q,k,v,q_cu_seqlens=None,**kwargs):
   return torch.cat([F.scaled_dot_product_attention(q[lo:hi].transpose(0,1).unsqueeze(0),k[lo:hi].transpose(0,1).unsqueeze(0),v[lo:hi].transpose(0,1).unsqueeze(0),dropout_p=0.,is_causal=False)[0].transpose(0,1).reshape(hi-lo,-1) for lo,hi in zip(q_cu_seqlens[:-1].tolist(),q_cu_seqlens[1:].tolist())])
  vision.VL_VISION_ATTENTION_FUNCTIONS['eager']=attention
  self.vision=vision.MoonViT3dPretrainedModel(vision.VisionTowerConfig(cfg)).to(torch.bfloat16).eval();w=load_file(str(ROOT/'.cache/kda_trained/model-00096-of-000096.selected.safetensors'));self.vision.load_state_dict({k.removeprefix('vision_tower.'):v for k,v in w.items()},strict=True);del w
  self.projector=vision.PatchMergerMLPV2(vision.ProjectorConfig(cfg)).to(torch.bfloat16).eval();w=load_file(str(ROOT/'.cache/kda_trained/model-00095-of-000096.selected.safetensors'));self.projector.load_state_dict({k.removeprefix('mm_projector.'):v for k,v in w.items()},strict=True);del w
  self.processor=KimiK3VisionProcessor(media_proc_cfg=json.loads((ASSETS/'preprocessor.txt').read_text())['media_proc_cfg'])
  receipt=json.loads((OUT/'embedding_rows.json').read_text());p=ROOT/receipt['path'];assert receipt['complete'] and hashlib.sha256(p.read_bytes()).hexdigest()==receipt['sha256'];x=torch.load(p,weights_only=True);self.token_ids=x['token_ids'];self.embeddings=x['weights'];self.config=config
  # Pinned original model's merge routine, retained for a bitwise oracle.
  tree=ast.parse((ASSETS/'modeling_kimi_k3.py').read_text());node=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_merge_input_ids_with_image_features')
  node.returns=None
  for arg in node.args.args:arg.annotation=None
  module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));ns={'torch':torch};exec(compile(module,str(ASSETS/'modeling_kimi_k3.py'),'exec'),ns);self.reference_merge=ns[node.name]
 def embed(self,ids):
  ids=torch.tensor(ids,dtype=torch.long);pos=torch.searchsorted(self.token_ids,ids);assert bool((pos<len(self.token_ids)).all()) and torch.equal(self.token_ids[pos],ids);return self.embeddings[pos]
 def encode(self,payloads,validate_merge=False):
  stages={};t=stamp();medias=[]
  for p in payloads:
   for image in p['images']:
    path=ROOT/image['path'];data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==image['sha256'];medias.append(dict(type='image',image=Image.open(io.BytesIO(data)).convert('RGB')))
  inp=self.processor.preprocess(medias,return_tensors='pt');stages['image_io_preprocess_ms']=elapsed(t)
  t=stamp();features=self.vision(inp['pixel_values'].to(torch.bfloat16),inp['grid_thws']) if medias else [];stages['vision_27_layers_ms']=elapsed(t)
  t=stamp();features=self.projector(features) if medias else [];stages['projector_ms']=elapsed(t)
  t=stamp();hidden=[];offset=0;checks=[]
  for p in payloads:
   image_features=features[offset:offset+len(p['images'])];offset+=len(p['images']);assert [int(x.shape[0]) for x in image_features]==[im['native_image_tokens'] for im in p['images']]
   emb=self.embed(p['input_ids']);pieces=[];last=0;image_index=0
   for i,tid in enumerate(p['input_ids']):
    if tid==p['image_placeholder_id']:
     pieces.extend([emb[last:i],image_features[image_index]]);last=i+1;image_index+=1
   pieces.append(emb[last:]);merged=torch.cat(pieces);assert len(merged)==p['native_total_tokens'];assert bool(merged.isfinite().all())
   if validate_merge and image_features:
    fake=types.SimpleNamespace(config=types.SimpleNamespace(**{k:self.config[k] for k in ['media_placeholder_token_id','pad_token_id','ignore_index']}));ids=torch.tensor([p['input_ids']]);ref=self.reference_merge(fake,image_features,emb.unsqueeze(0),ids,torch.ones_like(ids))[0][0];assert torch.equal(merged,ref);checks.append(dict(name=p['name'],bitwise_merge=True))
   hidden.append(merged)
  lengths=[len(x) for x in hidden];cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);hidden=torch.cat(hidden);stages['trained_embedding_merge_ms']=elapsed(t)
  return hidden,cu,stages,checks
class LayerRuntime:
 def __init__(self):
  self.impl=DenseLayer(weights())
  for n in ['kda_system','kda_optimality']:torch.ops.load_library(str(ROOT/'.cache/torch_extensions'/n/(n+'.so')))
 def forward(self,hidden,cu,pool,idx,optimized=False,cache=None,phases=False):
  t=stamp();(q,k,v,g,beta,gate),cache=self.impl.prepare(hidden,cu,cache);prep=elapsed(t)
  t=stamp()
  if optimized:o,_=torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,32,7,7)
  else:o,_=torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)
  kda=elapsed(t);t=stamp();output,block=self.impl.finish(hidden,o,gate);finish=elapsed(t)
  return output,block,cache,dict(qkv_conv_gate_ms=prep,kda_core_ms=kda,norm_projection_residual_mlp_ms=finish)
