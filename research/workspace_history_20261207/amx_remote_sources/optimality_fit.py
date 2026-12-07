"""Freeze the nonnegative CPU assignment model using calibration-only timings."""
from pathlib import Path
import hashlib,itertools,json,statistics,sys
assert Path('/.dockerenv').exists()
from optimality_common import ROOT,REPORT,GRID,work
sys.path.insert(0,str(ROOT/'.cache/research_py'))
import numpy as np
fits={};inputs={};residuals=[]
for P in [32,48,64,80,96]:
 runs=[]
 for rep in range(3):
  p=REPORT/f'calibration_c{P}_r{rep}.json';x=json.loads(p.read_text());assert x['complete'] and x['phase']=='calibration';runs.append(x);inputs[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 for C,V in GRID:
  X=[];Y=[]
  for i,row in enumerate(runs[0]['rows']):
   w=work(row['lengths'],row['heads'],P,C,V);X.append([1,w['critical_chunks'],w['critical_tokens']]);Y.append(statistics.median(z['rows'][i]['variants'][f'grid_C{C}_V{V}']['median_ms'] for z in runs))
  X=np.asarray(X,float);Y=np.asarray(Y,float);scale=np.maximum(np.linalg.norm(X,axis=0),1);Xs=X/scale
  candidates=[]
  for mask in range(1,8):
   cols=[i for i in range(3) if mask&(1<<i)];coef=np.linalg.lstsq(Xs[:,cols],Y,rcond=None)[0]
   if np.any(coef<0):continue
   z=np.zeros(3);z[cols]=coef/scale[cols];candidates.append((float(np.square(X@z-Y).sum()),z))
  _,z=min(candidates,key=lambda item:item[0]);pred=X@z
  fits[f'{P}:{C}:{V}']={'coefficients_ms':z.tolist(),'calibration_cells':len(Y),'calibration_MAPE_percent':float(np.mean(np.abs(pred-Y)/Y)*100)}
  residuals.extend((np.abs(pred-Y)/Y*100).tolist())
policy={'complete':True,'frozen_before_evaluation':True,'configuration_space':{'chunk':[16,32,64,128],'value_rows':[16,32,64,128],'producer_flags':28,'schedule':0},'objective':'min over the 16 feasible (C,V) choices of sigma_setup + t_chunk * maximum assigned chunk count + t_token * maximum assigned actual tokens. Nonnegative effective costs calibrated separately per P/C/V; effective costs do not identify bandwidth or instruction rates.','fits':fits,'input_hashes':inputs,'calibration_cells':480,'calibration_shapes':'Synthetic seed418630: T32/129/513, H12/96, B1; three processes per core budget; no evaluation image timing used.','calibration_median_APE_percent':statistics.median(residuals),'fitter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model_sha256':hashlib.sha256((ROOT/'research/kda_system/optimality_common.py').read_bytes()).hexdigest(),'scope':'A finite-space, calibrated model minimizer, not a global optimality theorem. Evaluation regret and failures must be reported.'}
(REPORT/'policy.json').write_text(json.dumps(policy,indent=2)+'\n');print('CPU POLICY FROZEN',len(fits),'configurations; calibration median APE',policy['calibration_median_APE_percent'])
