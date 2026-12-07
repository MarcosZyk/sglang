"""Equivalent O(B) metadata calculation for the frozen finite model.
The frozen calibration/predictor sources remain untouched. No kernel retuning.
"""
from pathlib import Path
from functools import lru_cache
import hashlib,json,math
from optimality_common import ROOT,REPORT,GRID,work as reference_work,choose as reference_choose
assert Path('/.dockerenv').exists()
_policy=json.loads((REPORT/'policy.json').read_text())
POLICY_SHA256=hashlib.sha256((REPORT/'policy.json').read_bytes()).hexdigest()
def work(lengths,H,P,C,V):
 n=H*(128//V);J=len(lengths)*n;G=math.ceil(J/P) if J else 1
 if not J:return dict(tasks=0,grain=1,callbacks=0,critical_chunks=0,critical_tokens=0)
 chunks=[math.ceil(L/C) for L in lengths];pc=[0];pt=[0]
 for c,L in zip(chunks,lengths):pc.append(pc[-1]+n*c);pt.append(pt[-1]+n*L)
 def prefix(t):
  i,a=divmod(t,n)
  if i==len(lengths):return pc[-1],pt[-1]
  return pc[i]+a*chunks[i],pt[i]+a*lengths[i]
 mc=mt=0;boundaries=set()
 for i,(c,L) in enumerate(zip(chunks,lengths)):
  start=i*n;end=start+n
  if math.ceil(start/G)*G+G<=end:mc=max(mc,G*c);mt=max(mt,G*L)
  boundaries.add(start//G);boundaries.add((end-1)//G)
 for b in boundaries:
  lo=b*G;hi=min(lo+G,J);a,t=prefix(lo);aa,tt=prefix(hi)
  mc=max(mc,aa-a);mt=max(mt,tt-t)
 return dict(tasks=J,grain=G,callbacks=math.ceil(J/G),critical_chunks=mc,critical_tokens=mt)
def predict(P,lengths,H,C,V):
 w=work(lengths,H,P,C,V);z=_policy['fits'][f'{P}:{C}:{V}']['coefficients_ms']
 return z[0]+z[1]*w['critical_chunks']+z[2]*w['critical_tokens']
@lru_cache(maxsize=4096)
def configuration(cores,heads,lengths):
 if cores not in [32,48,64,80,96]:raise ValueError('unsupported calibrated core budget')
 return min(GRID,key=lambda cv:(predict(cores,lengths,heads,*cv),-cv[1],cv[0]))
def update(k,delta,alpha,states,indices,cu,*,cores,lengths=None):
 import torch
 if lengths is None:
  bounds=cu.tolist();lengths=tuple(b-a for a,b in zip(bounds[:-1],bounds[1:]))
 else:lengths=tuple(lengths)
 C,V=configuration(cores,k.shape[1],lengths)
 if not hasattr(update,'loaded'):
  torch.ops.load_library(str(ROOT/'.cache/torch_extensions/kda_optimality/kda_optimality.so'));update.loaded=True
 return torch.ops.kda_optimality.update(k,delta,alpha,states,indices,cu,C,28,V,0)
if __name__=='__main__':
 import random,statistics,time
 rng=random.Random(418634);checks=0
 shapes=[(),(0,),(1,),(256,),(1024,),(64,384),(0,33,0,513)]+[tuple(rng.randrange(0,4097) for _ in range(rng.randrange(1,9))) for _ in range(200)]
 for lengths in shapes:
  for H in [1,12,24,48,96]:
   for P in [32,48,64,80,96]:
    for C,V in GRID:
     assert work(lengths,H,P,C,V)==reference_work(lengths,H,P,C,V),(lengths,H,P,C,V);checks+=1
    assert configuration(P,H,lengths)==reference_choose(_policy,P,lengths,H);checks+=1
 rows=[]
 for P,H,lengths in [(32,12,(256,)),(96,12,(1024,)),(32,96,(1024,)),(96,96,(256,256,256,256)),(96,24,(64,384))]:
  cold=[];cached=[]
  for _ in range(50):
   configuration.cache_clear();begin=time.perf_counter_ns();C,V=configuration(P,H,lengths);cold.append((time.perf_counter_ns()-begin)/1e6)
   begin=time.perf_counter_ns()
   for _ in range(1000):configuration(P,H,lengths)
   cached.append((time.perf_counter_ns()-begin)/1e6/1000)
  rows.append(dict(cores=P,heads=H,lengths=lengths,chunk=C,rows=V,cold_selection_median_ms=statistics.median(cold),cached_lookup_median_ms=statistics.median(cached)))
 report={'complete':True,'equivalence_checks':checks,'policy_sha256':POLICY_SHA256,'reference_model_sha256':hashlib.sha256((ROOT/'research/kda_system/optimality_common.py').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows,'scope':'Exact metadata and choice equivalence to the frozen model, with O(B) sequence boundaries instead of enumerated tasks; no policy/kernel change. Metadata overhead only: excludes cu extraction, library loading, HTTP/scheduler and kernel.'}
 (REPORT/'dispatch_fast.json').write_text(json.dumps(report,indent=2)+'\n');print('EQUIVALENT FAST DISPATCH',json.dumps(report,indent=2))
