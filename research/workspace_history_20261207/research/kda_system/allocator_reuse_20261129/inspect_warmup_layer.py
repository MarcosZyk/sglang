import json,sys
from pathlib import Path
p=Path(sys.argv[1]); xs=[json.loads(s) for s in p.read_text().splitlines() if s]
for x in xs[:9]:
 c=x['control']; a=x.get('scale_audit',{})
 print(c['phase'],c['length'],c['rep'], 'layer_ms',round(x['layer_ns']['total']/1e6,2),'layer_faults',a.get('layer_minflt'),'proj_faults',a.get('input_projection_minflt'),'op_faults',a.get('kda_operator_minflt'),'proj_ms',round(x['attention_ns']['input_projection']/1e6,2),'op_ms',round(x['attention_ns']['operator_wall']/1e6,2))
