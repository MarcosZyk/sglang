import json,sys
from pathlib import Path
xs=[json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines() if s]
for i,x in enumerate(xs[:15]):
 c=x['control']; b=x['pool_before']; a=x['pool_after']
 print(i,c['phase'],c.get('length'),c.get('rep'), 'reserve_MB',round(x['plan_reservation_bytes']/1048576,1),'faults',x['forward_minflt'],'cached_MB',round(a['cached_bytes']/1048576,1),'live_MB',round(a['live_bytes']/1048576,1),'misses',a['misses']-b['misses'],'hits',a['hits']-b['hits'])
 misses={int(k):v-b['misses_by_size'].get(k,0) for k,v in a['misses_by_size'].items() if v>b['misses_by_size'].get(k,0)}
 print(' ',sorted(((round(k/1048576,2),v) for k,v in misses.items()),reverse=True)[:25])
peak=xs[-1]['pool_after']['peak_live_by_capacity']
print('peak_sum_MB',sum(int(k)*v for k,v in peak.items())/1048576)
print('peak_live',[(round(int(k)/1048576,2),v) for k,v in peak.items() if v])
