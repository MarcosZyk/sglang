"""Explicit finite configuration space and CPU assignment-cost predictor."""
from pathlib import Path
import itertools,math
CHUNKS=[16,32,64,128];TILES=[16,32,64,128]
GRID=list(itertools.product(CHUNKS,TILES))
ROOT=Path('/workspace');REPORT=ROOT/'reports/kda_system/optimality'
def work(lengths,H,P,C,V):
 R=128//V;cost=[(math.ceil(L/C),L) for L in lengths for _ in range(H*R)]
 J=len(cost);G=math.ceil(J/P) if J else 1
 blocks=[cost[x:x+G] for x in range(0,J,G)]
 return {'tasks':J,'grain':G,'callbacks':len(blocks),'critical_chunks':max((sum(x[0] for x in b) for b in blocks),default=0),'critical_tokens':max((sum(x[1] for x in b) for b in blocks),default=0)}
def predict(policy,P,lengths,H,C,V):
 w=work(lengths,H,P,C,V);z=policy['fits'][f'{P}:{C}:{V}']['coefficients_ms']
 return z[0]+z[1]*w['critical_chunks']+z[2]*w['critical_tokens']
def choose(policy,P,lengths,H):
 return min(GRID,key=lambda cv:(predict(policy,P,lengths,H,*cv),-cv[1],cv[0]))
