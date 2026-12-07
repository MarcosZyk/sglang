from pathlib import Path
import datetime,json
assert Path('/.dockerenv').exists()
O=Path('/workspace/reports/kda_system/matched_long_context_20261109');s=json.loads((O/'status.json').read_text());a=s['active']
r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete=s['complete'],cohorts=len(s['rows']),active=a)
if isinstance(a,dict):
 name='matched_'+a['case']+'_r'+str(a['rep'])+'_'+a['label'];xs=[]
 for line in (O/'forward_profile.jsonl').read_text().splitlines():
  try:z=json.loads(line)
  except json.JSONDecodeError:continue
  if z['measurement']==name:xs.append(z)
 p=[z for z in xs if z['mode']=='1'];d=[z for z in xs if z['mode']=='2']
 r.update(prefill_tokens=sum(z['tokens'] for z in p),chunks=len(p),decode_forwards=len(d),profiled_forward_ms=sum(z['model_forward_ns'] for z in xs)/1e6)
 if p:r['last_prefill_ms']=p[-1]['model_forward_ns']/1e6;r['last_prefill_runqueue_ms']=p[-1]['caller_schedstat_delta'][1]/1e6
 if d:r['last_decode_ms']=d[-1]['model_forward_ns']/1e6
print(json.dumps(r,separators=(',',':')),flush=True)
