"""Ordinary HTTP prefill/decode, chunked continuation and batch smoke; dummy only."""
from pathlib import Path
import json, time, urllib.request
assert Path('/.dockerenv').exists()
base='http://127.0.0.1:30000';report=Path('/workspace/reports/kimi_linear_e2e')
with urllib.request.urlopen(base+'/get_model_info',timeout=3) as r:info=json.load(r)
assert info['model_path'].endswith('/dummy_model')
records=[]
for lengths in [[17], [3073], [1024, 33]]:
 ids=[([163584,390,401,503]*((length+3)//4))[:length] for length in lengths]
 body=dict(input_ids=ids[0] if len(ids)==1 else ids,
           sampling_params=dict(max_new_tokens=8,temperature=0,ignore_eos=True))
 t=time.monotonic()
 with urllib.request.urlopen(urllib.request.Request(base+'/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=120) as r:result=json.load(r)
 items=result if isinstance(result,list) else [result]
 assert len(items)==len(lengths)
 for length,item in zip(lengths,items):
  assert item['meta_info']['prompt_tokens']==length
  assert item['meta_info']['completion_tokens']==8
 records.append(dict(lengths=lengths,output_tokens=8,elapsed=time.monotonic()-t,result=result))
 print('PASS DUMMY HTTP',lengths,'=> 8 tokens/request',flush=True)
record=dict(complete=True,dummy=True,scope='Random four-layer/native-256-expert integration; not trained-model quality or research latency evidence',model_info=info,cases=records)
(report/'dummy_http_smoke.json').write_text(json.dumps(record,indent=2)+'\n')
