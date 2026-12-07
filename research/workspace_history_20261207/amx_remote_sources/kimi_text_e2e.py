"""Full trained-model text generation and raw streaming latency; Docker only.

These are CPU feasibility/generalization checks, not SLO, concurrency, or a
statistical serving benchmark. Record exact input/output lengths and responses.
"""
from pathlib import Path
import argparse, hashlib, json, time, urllib.request
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kimi_linear_e2e'
a=argparse.ArgumentParser();a.add_argument('--wait',action='store_true');a.add_argument('--lengths',default='1024,4096,16384');a.add_argument('--max-new',type=int,default=32);a.add_argument('--tag',default='initial');a.add_argument('--skip-chat',action='store_true');args=a.parse_args()
base='http://127.0.0.1:30000';deadline=time.monotonic()+3600
while True:
 try:
  with urllib.request.urlopen(base+'/get_model_info',timeout=3) as r:info=json.load(r)
  if not info['model_path'].endswith('/Kimi-Linear-48B-A3B-Instruct'):raise RuntimeError('Wrong model served')
  with urllib.request.urlopen(base+'/health',timeout=3) as r:assert r.status==200
  break
 except Exception:
  if not args.wait or time.monotonic()>deadline:raise
  time.sleep(15)
receipt=json.loads((report/'model_receipt.json').read_text());assert receipt['complete']
from transformers import AutoTokenizer
model=root/'models/Kimi-Linear-48B-A3B-Instruct'
tokenizer=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
records=[]

def stream_request(payload,endpoint):
 start=time.perf_counter();first=None;events=[];final=None
 req=urllib.request.Request(base+endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=1800) as response:
  for raw in response:
   if not raw.startswith(b'data:'):continue
   data=raw[5:].strip()
   if data==b'[DONE]':break
   event=json.loads(data);elapsed=time.perf_counter()-start
   if 'error' in event:raise RuntimeError(event['error'])
   if endpoint=='/generate':
    count=event.get('meta_info',{}).get('completion_tokens',0)
    meaningful=count>0
   else:
    count=None;choices=event.get('choices') or []
    meaningful=bool(choices and choices[0].get('delta',{}).get('content'))
   if meaningful and first is None:first=elapsed
   events.append(dict(elapsed_s=elapsed,completion_tokens=count,event=event));final=event
 end=time.perf_counter()-start
 if final is None or first is None:raise RuntimeError('No generated text received')
 return dict(e2e_s=end,ttft_s=first,events=events,final=final)

if not args.skip_chat:
 for label,prompt,expected in [('arithmetic','What is 17 plus 25? Reply with only the number.','42'),('amx_chinese','用一句中文解释 AMX 对矩阵乘法的作用。',None)]:
  payload=dict(model='kimi-linear-48b-a3b',messages=[dict(role='system',content='You are a helpful assistant provided by Moonshot-AI.'),dict(role='user',content=prompt)],max_tokens=64,temperature=0,stream=True,stream_options=dict(include_usage=True))
  result=stream_request(payload,'/v1/chat/completions')
  chunks=[z['event']['choices'][0].get('delta',{}).get('content','') for z in result['events'] if z['event'].get('choices')]
  text=''.join(chunks);result.update(label=label,prompt=prompt,generated_text=text,expected=expected)
  if expected is not None:result['simple_answer_check']=text.strip()==expected
  records.append(result);print('CHAT',label,repr(text),'TTFT',round(result['ttft_s'],3),'E2E',round(result['e2e_s'],3),flush=True)
  (report/f'text_e2e_{args.tag}.partial.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')

prefix=tokenizer.encode('<|im_system|>system<|im_middle|>You are a helpful assistant provided by Moonshot-AI.<|im_end|><|im_user|>user<|im_middle|>Read these engineering records.\n',add_special_tokens=False)
suffix=tokenizer.encode('\nThe release access code is 7319.\nWhat is the release access code? Reply with just the four-digit code.<|im_end|><|im_assistant|>assistant<|im_middle|>',add_special_tokens=False)
paragraph=tokenizer.encode('The service processes document requests on CPU servers. Matrix multiplication accelerators support the attention and feed-forward layers. Each record describes resource allocation, queueing, and deployment settings.\n',add_special_tokens=False)
for length in [int(z) for z in args.lengths.split(',') if z]:
 fill=length-len(prefix)-len(suffix)
 if fill<0:raise ValueError('Requested prompt too short')
 ids=prefix+(paragraph*((fill+len(paragraph)-1)//len(paragraph)))[:fill]+suffix
 assert len(ids)==length
 payload=dict(input_ids=ids,sampling_params=dict(max_new_tokens=args.max_new,temperature=0,ignore_eos=True),stream=True)
 result=stream_request(payload,'/generate');meta=result['final']['meta_info']
 assert meta['prompt_tokens']==length and meta['completion_tokens']==args.max_new,(meta,length)
 result.update(label=f'text_{length}',input_tokens=length,output_tokens=meta['completion_tokens'],batch_size=1,
               prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),generated_text=result['final'].get('text'))
 result['tpot_s']=(result['e2e_s']-result['ttft_s'])/max(1,meta['completion_tokens']-1)
 records.append(result)
 print('TEXT',length,'OUT',meta['completion_tokens'],'TTFT',round(result['ttft_s'],3),'TPOT',round(result['tpot_s'],4),'E2E',round(result['e2e_s'],3),flush=True)
 (report/f'text_e2e_{args.tag}.partial.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')

record=dict(complete=True,model_info=info,model_revision=receipt['revision'],weight_bytes=receipt['weight_bytes'],
 scope='Complete trained 48B CPU feasibility and pure-text length checks; fixed-output measurements include forced continuation after EOS; single requests, no SLO or accuracy-suite claim',cases=records,
 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(report/f'text_e2e_{args.tag}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
launch=report/'full_launch_optimized.json'
if launch.exists():
 z=json.loads(launch.read_text());z['complete']=True;z['http_validation']=f'text_e2e_{args.tag}.json';launch.write_text(json.dumps(z,indent=2)+'\n')
print('COMPLETE FULL TRAINED MODEL TEXT CHECKS',flush=True)
