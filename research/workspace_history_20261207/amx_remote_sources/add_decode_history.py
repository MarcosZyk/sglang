from pathlib import Path
assert Path('/.dockerenv').exists()
p=Path('/workspace/research/kda_system/long_history.py');s=p.read_text()
if 'for steps in [512,1024]:' in s:
 print('Decode history tests already installed');raise SystemExit(0)
s=s.replace('import os,json,time,math','import os,json,time,math,statistics')
anchor="  (r/'long_history.json').write_text"
insert="""  for steps in [512,1024]:
   rpool=ref.clone();cpool=cand.clone();times=[];output_errors=[];cu1=torch.tensor([0,1],dtype=torch.int32)
   q,k,v,g,b=make(steps)
   for j in range(steps):
    inp=tuple(z[j:j+1].contiguous() for z in [q,k,v,g,b]);ro,_=torch.ops.kda_system.forward(*inp,rpool,idx,cu1,32,2);t=time.perf_counter_ns();co,_=torch.ops.kda_system.forward(*inp,cpool,idx,cu1,32,7);times.append((time.perf_counter_ns()-t)/1e6)
    if (j+1)%128==0:output_errors.append(error(co,ro))
   state_err=error(cpool,rpool);assert state_err['finite'] and state_err['normalized_rms']<.02 and all(x['finite'] and x['normalized_rms']<.02 for x in output_errors)
   rows.append({'kind':kind,'history':history,'decode_steps':steps,'heads':H,'state_bytes':cpool.numel()*cpool.element_size(),'decode_output_checks':output_errors,'decode_state':state_err,'diagnostic_decode_ms':{'total':sum(times),'median_per_step':statistics.median(times)},'scope':'512/1024 one-token operator calls fed fixed recorded/synthetic inputs; no autoregressive text generation, projection or other model layers'})
"""
assert anchor in s;s=s.replace(anchor,insert+anchor);p.write_text(s)
