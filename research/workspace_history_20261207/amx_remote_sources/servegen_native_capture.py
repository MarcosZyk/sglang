"""Trained image/text captures; sequential after kernel campaign."""
from pathlib import Path
import os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
cpus=configure(64)
import hashlib,json,time,torch
from servegen_native import NativeFrontend,ROOT,OUT,CACHE
from complete_layer_impl import H,D,error
from servegen_native import LayerRuntime
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);affinity=verify(64,cpus);frontend=NativeFrontend();layer=LayerRuntime();payloads=json.loads((OUT/'payloads.json').read_text());assert payloads['complete'];rows=[];capture_dir=CACHE/'hidden';capture_dir.mkdir(exist_ok=True)
for payload in payloads['rows']:
 path=capture_dir/(payload['name']+'.pt');t=time.perf_counter_ns();hidden,cu,stages,merge=frontend.encode([payload],validate_merge=True);capture_ms=(time.perf_counter_ns()-t)/1e6
 torch.save(dict(hidden=hidden,cu=cu,indices=torch.tensor([0],dtype=torch.int32)),path)
 checks={}
 if payload['kind']=='quantile':
  # Independent full-layer FP64 recurrence on a causal prefix; old complete
  # core's independent whole-stream validation remains in prior artifact.
  n=min(33,len(hidden));pcu=torch.tensor([0,n],dtype=torch.int32);pool=torch.zeros(2,H,D,D);idx=torch.tensor([0],dtype=torch.int32)
  expected=layer.impl.forward(hidden[:n],pcu,pool,idx,oracle=True)[0];reference_state=pool.clone();pool.zero_();actual=layer.forward(hidden[:n],pcu,pool,idx,optimized=True)[0]
  checks=dict(fp64_prefix_output=error(actual,expected),fp64_prefix_state=error(pool,reference_state));assert all(c['finite'] and c['normalized_rms']<.02 for c in checks.values())
 row=dict(name=payload['name'],kind=payload['kind'],source_request_id=payload['source']['request_id'],source_input_tokens=payload['source']['total_input_tokens'],native_total_tokens=len(hidden),native_image_fraction=payload['native_image_fraction'],native_category=payload['native_category'],path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stages_diagnostic_ms=stages,total_capture_diagnostic_ms=capture_ms,merge_checks=merge,checks=checks);rows.append(row)
 record=dict(complete=False,rows=rows,affinity=affinity,payload_sha256=hashlib.sha256((OUT/'payloads.json').read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),frontend_sha256=hashlib.sha256((ROOT/'research/kda_system/servegen_native.py').read_bytes()).hexdigest(),scope='Trained27-layer vision/projector, exact selected trained text embeddings, native chat/media markers, complete K3 layer0 causal-prefix independent validation. Capture stage milliseconds are single diagnostics, not repeated benchmarks. Surrogate content; no complete VLM generation.')
 (OUT/'native_capture.json').write_text(json.dumps(record,indent=2)+'\n');print('NATIVE MIXED CAPTURE',payload['name'],len(hidden),stages,checks,flush=True)
record['complete']=True;(OUT/'native_capture.json').write_text(json.dumps(record,indent=2)+'\n')
