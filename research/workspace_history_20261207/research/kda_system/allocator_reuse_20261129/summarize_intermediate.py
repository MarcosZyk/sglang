import json,statistics as st,sys
from pathlib import Path
root=Path('/workspace')
c=Path(sys.argv[1]); d=root/'research/kda_system/a3b_length_sweep_20261129/scale_audit_evidence/scale_audit_20261129T105435Z'
cs=json.loads((c/'status.json').read_text()); ds=json.loads((d/'status.json').read_text())
assert cs['complete'] and ds['complete']
for length in (1536,3072):
 key=str(length)
 assert cs['outputs_by_length'][key]==ds['outputs_by_length'][key]
 def clocks(p):
  rows=[json.loads(s) for s in (p/'load_0/layer_trace.jsonl').read_text().splitlines() if s]
  return [x for x in rows if x['control']['phase']=='measurement' and x['control']['length']==length]
 a=clocks(c); b=clocks(d)
 assert len(a)==4 and len(b)==4
 pool=[json.loads(s) for s in (c/'load_0/pool_trace.jsonl').read_text().splitlines() if s]
 pool=[x for x in pool if x['control']['phase']=='measurement' and x['control']['length']==length]
 assert len(pool)==4
 q=lambda xs:st.median(xs)
 layer_a=q(x['layer_ns']['total']/1e6 for x in a); layer_b=q(x['layer_ns']['total']/1e6 for x in b)
 e2e_a=q(x['e2e_ms'] for x in cs['rows'] if x['length']==length)
 e2e_b=q(x['e2e_ms'] for x in ds['rows'] if x['length']==length)
 print(length,'ids',cs['outputs_by_length'][key],'layer',round(layer_b,2),'->',round(layer_a,2),'e2e',round(e2e_b,2),'->',round(e2e_a,2),'layer_faults',[x['scale_audit']['layer_minflt'] for x in a],'pool_misses',[x['pool_after']['misses']-x['pool_before']['misses'] for x in pool])
