"""Cached configuration dispatch for the frozen outgoing policy, inside Docker."""
from pathlib import Path
from functools import lru_cache
import hashlib,json
from optimality_common import ROOT,REPORT,choose
assert Path('/.dockerenv').exists()
_policy=json.loads((REPORT/'policy.json').read_text());POLICY_SHA256=hashlib.sha256((REPORT/'policy.json').read_bytes()).hexdigest()
@lru_cache(maxsize=4096)
def configuration(cores,heads,lengths):
 if cores not in [32,48,64,80,96]:raise ValueError('unsupported calibrated core budget')
 return choose(_policy,cores,lengths,heads)
_loaded=False
def update(k,delta,alpha,states,indices,cu,*,cores,lengths=None):
 global _loaded
 import torch
 if lengths is None:
  bounds=cu.tolist();lengths=tuple(b-a for a,b in zip(bounds[:-1],bounds[1:]))
 else:lengths=tuple(lengths)
 C,V=configuration(cores,k.shape[1],lengths)
 if not _loaded:
  torch.ops.load_library(str(ROOT/'.cache/torch_extensions/kda_optimality/kda_optimality.so'));_loaded=True
 return torch.ops.kda_optimality.update(k,delta,alpha,states,indices,cu,C,28,V,0)
if __name__=='__main__':
 import statistics,time
 rows=[]
 for P,H,lengths in [(32,12,(256,)),(96,12,(1024,)),(32,96,(1024,)),(96,96,(256,256,256,256)),(96,24,(64,384))]:
  cold=[];cached=[]
  for _ in range(50):
   configuration.cache_clear();begin=time.perf_counter_ns();C,V=configuration(P,H,lengths);cold.append((time.perf_counter_ns()-begin)/1e6)
   begin=time.perf_counter_ns()
   for _ in range(1000):configuration(P,H,lengths)
   cached.append((time.perf_counter_ns()-begin)/1e6/1000)
  rows.append({'cores':P,'heads':H,'lengths':lengths,'chunk':C,'rows':V,'cold_selection_median_ms':statistics.median(cold),'cached_lookup_median_ms':statistics.median(cached)})
 (REPORT/'dispatch_overhead.json').write_text(json.dumps({'complete':True,'policy_sha256':POLICY_SHA256,'rows':rows,'scope':'Python metadata-selection and cached lookup only; kernel campaigns select before timing. Does not include cu extraction, scheduler/HTTP or full-model latency. Cold choice scans all configurations; cached lookup amortizes repeated shapes.','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
 print('CONFIGURATION DISPATCH OVERHEAD MEASURED',rows)
