from pathlib import Path
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system');p=Path('/workspace/research/kda_system/download_selected_weights.py');s=p.read_text();(r/'download_source_initial.py').write_text(s)
s=s.replace("records=[]\ndef retrieve", "records=[];previous=json.loads((r/'selected_weights.json').read_text())['records'] if (r/'selected_weights.json').exists() else []\ndef retrieve")
s=s.replace("records.append({'shard':s['shard'],'path':str(path.relative_to('/workspace')),'bytes':path.stat().st_size,'cached':True});continue", "cached=next((x for x in previous if x['shard']==s['shard']),{'shard':s['shard'],'path':str(path.relative_to('/workspace')),'bytes':path.stat().st_size});cached['cached']=True;records.append(cached);continue")
old=""" jobs=[]
 for name,v in selected:
  lo,hi=v['data_offsets'];outlo=header[name]['data_offsets'][0]
  for start in range(lo,hi,16*1024**2):
   end=min(hi,start+16*1024**2);jobs.append((s['shard'],8+s['header_length']+start,8+s['header_length']+end-1,offset+outlo+start-lo))
"""
new=""" jobs=[];groups=[]
 for name,v in selected:
  lo,hi=v['data_offsets'];outlo=header[name]['data_offsets'][0]
  if groups and groups[-1][1]==lo:groups[-1][1]=hi
  else:groups.append([lo,hi,outlo])
 for lo,hi,outlo in groups:
  for start in range(lo,hi,16*1024**2):
   end=min(hi,start+16*1024**2);jobs.append((s['shard'],8+s['header_length']+start,8+s['header_length']+end-1,offset+outlo+start-lo))
"""
assert old in s;s=s.replace(old,new);p.write_text(s)
for partial in Path('/workspace/.cache/kda_trained').glob('*.partial'):
 partial.rename(partial.with_suffix('.initial_partial'))
