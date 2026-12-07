"""Two genuine 1024-token text requests in one full trained-model batch; Docker only."""
from pathlib import Path
import json,time,urllib.request,hashlib
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kimi_linear_e2e'
while not (report/'text_e2e_initial.json').exists():time.sleep(15)
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(root/'models/Kimi-Linear-48B-A3B-Instruct'),trust_remote_code=True,local_files_only=True)
prefix=tok.encode('<|im_system|>system<|im_middle|>You are a helpful assistant.<|im_end|><|im_user|>user<|im_middle|>',add_special_tokens=False)
paragraph=tok.encode('Engineering records describe CPU matrix accelerators, deployment settings, and request scheduling.\n',add_special_tokens=False)
inputs=[]
for code in ['7319','8213']:
 suffix=tok.encode(f'\nThe access code is {code}. What is the access code? Reply with only the code.<|im_end|><|im_assistant|>assistant<|im_middle|>',add_special_tokens=False)
 fill=1024-len(prefix)-len(suffix);ids=prefix+(paragraph*((fill+len(paragraph)-1)//len(paragraph)))[:fill]+suffix
 assert len(ids)==1024;inputs.append(ids)
body=dict(input_ids=inputs,sampling_params=dict(max_new_tokens=32,temperature=0,ignore_eos=True))
start=time.perf_counter()
with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:30000/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=300) as response:results=json.load(response)
elapsed=time.perf_counter()-start
assert len(results)==2
for result in results:assert result['meta_info']['prompt_tokens']==1024 and result['meta_info']['completion_tokens']==32
record=dict(complete=True,batch_size=2,input_tokens=[1024,1024],output_tokens=[32,32],e2e_s=elapsed,
 results=results,prompt_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
 scope='Complete trained 48B CPU batched text feasibility; forced output length; no TTFT or concurrent serving SLO claim')
(report/'text_e2e_batch.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print('FULL MODEL TEXT BATCH',record['input_tokens'],'=>',record['output_tokens'],'E2E',round(elapsed,3),flush=True)
