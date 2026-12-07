"""Native K3 surrogate image/text payloads + selected trained embedding rows.
No original ServeGen prompt/pixels or image resolution is publicly available.
"""
from pathlib import Path
import concurrent.futures,hashlib,io,json,math,os,struct,sys,time,urllib.request
assert Path('/.dockerenv').exists()
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation';assets=ROOT/'reports/kda_system/assets';DEST=ROOT/'.cache/servegen_evaluation';DEST.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(assets.parent))
from assets.tokenization_kimi import TikTokenTokenizer
from assets.kimi_k3_vision_processing import KimiK3VisionProcessor
from transformers import AddedToken
from PIL import Image,ImageDraw
import torch
cfg=json.loads((assets/'tokenizer_config.json').read_text());added={int(k):AddedToken(**v) for k,v in cfg['added_tokens_decoder'].items()};tok=TikTokenTokenizer(vocab_file=str(assets/'tiktoken.model'),added_tokens_decoder=added,**{k:v for k,v in cfg.items() if k in ['bos_token','eos_token','pad_token','unk_token','additional_special_tokens']})
proc=KimiK3VisionProcessor(media_proc_cfg=json.loads((assets/'preprocessor.txt').read_text())['media_proc_cfg']);plan=json.loads((OUT/'plan.json').read_text());image_dir=OUT/'images';image_dir.mkdir(exist_ok=True)
paragraph='Review the observations and summarize the task status. The record lists completed checks, pending actions, counts, and timestamps. Explain which step to take next.\n';text_seed=tok._encode_text_piece(paragraph,False);output_seed=tok._encode_text_piece('The observations show a pending task. Review the recorded details before the next action.\n',False)
def geometry(budget):
 n=max(1,budget);best=None
 for w in range(1,math.ceil(math.sqrt(n)*2)+2):
  for h in {max(1,round(n/w)),max(1,math.floor(n/w)),max(1,math.ceil(n/w))}:
   aspect=w/h
   if not .5<=aspect<=2:continue
   rank=(abs(w*h-n)/n+.005*abs(math.log(aspect)),abs(w*h-n),w+h,w)
   if best is None or rank<best[0]:best=(rank,w,h)
 assert best;return best[1]*28,best[2]*28
requests=[]
for r in plan['payload_requests']:requests.append((r['pilot_id'],r,'quantile'))
for r in plan['chronological_stream'][:16]:requests.append((f"arrival_{r['request_id']}",r,'chronological_first16'))
rows=[];required=set()
for name,r,kind in requests:
 ids=(text_seed*((r['text_tokens']+len(text_seed)-1)//len(text_seed)))[:r['text_tokens']];text=tok.decode(ids);content=[dict(type='text',text=text)];images=[];prompts=[]
 for i,budget in enumerate(r['image_tokens']):
  width,height=geometry(budget);path=image_dir/f'{name}_{i}.png';im=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(im);draw.rectangle((0,0,width,min(48,height)),fill=(32,48,68));draw.text((4,4),'Task record',fill='white')
  for line in range(1,max(2,height//36)):
   y=48+line*28;draw.text((4,y),f'{line:02d} pending {line*7}',fill=(15,25,45));draw.rectangle((width//2,y,max(width//2,width-4),y+8),fill=(90,150,200))
  im.save(path);native=proc.media_tokens_calculator({'type':'image','image':im});images.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),width=width,height=height,source_image_tokens=budget,native_image_tokens=native));prompts.append(proc.make_image_prompt(width,height));content.append(dict(type='image',image=None))
 messages=[dict(role='user',content=content)];input_ids=tok.apply_chat_template(messages,tokenize=True,image_prompts=prompts,thinking=False,add_generation_prompt=True);pad_id=tok.convert_tokens_to_ids('<|media_pad|>');assert input_ids.count(pad_id)==len(images)
 output_ids=(output_seed*((r['output_tokens']+len(output_seed)-1)//len(output_seed)))[:r['output_tokens']];required.update(input_ids);required.update(output_ids)
 native_image=sum(z['native_image_tokens'] for z in images);native_text=len(input_ids)-len(images);native_total=native_image+native_text;rho=native_image/native_total
 rows.append(dict(name=name,kind=kind,source=r,input_ids=input_ids,output_ids=output_ids,image_placeholder_id=pad_id,images=images,surrogate_text=text,native_image_tokens=native_image,native_nonimage_tokens=native_text,native_total_tokens=native_total,native_image_fraction=rho,native_category='text_heavy' if rho<=.2 else 'image_heavy' if rho>=.8 else 'mixed',text_content_tokens=len(tok._encode_text_piece(text,False))))
payload=dict(complete=True,rows=rows,required_token_ids=sorted(required),plan_sha256=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest(),source_revision='f831ab66814297da540d832a5235f8e904f29d06',scope='Native tokenizer/chat delimiters; deterministic surrogate text/pixels with nearest aspect-bounded K3 token budgets. Native counts include all chat/media markers. Not original production payload or measured original resolution. Output ids are teacher-forced controls, not generated answers.')
(OUT/'payloads.json').write_text(json.dumps(payload,indent=2)+'\n');print('PAYLOADS',len(rows),'embedding rows',len(required),flush=True)
# Fetch only the exact trained rows required by these frozen surrogate payloads.
revision=payload['source_revision'];shard='model-00094-of-000096.safetensors';url=f'https://hf-mirror.com/moonshotai/Kimi-K3/resolve/{revision}/{shard}'
def retrieve(lo,hi):
 errors=[]
 for attempt in range(5):
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'AMX-ServeGen-Evaluation/1.0'})
   with urllib.request.urlopen(req,timeout=60) as f:
    cr=f.headers.get('Content-Range','');assert f.status==206 and cr.startswith(f'bytes {lo}-{hi}/'),(f.status,cr);data=f.read(hi-lo+2)
   assert len(data)==hi-lo+1;return data,dict(lo=lo,hi=hi,content_range=cr,sha256=hashlib.sha256(data).hexdigest(),errors=errors)
  except Exception as e:errors.append(repr(e));time.sleep(1+attempt)
 raise RuntimeError((lo,hi,errors))
cache=OUT/'embedding_header.json'
if cache.exists():header_record=json.loads(cache.read_text());header=header_record['header'];header_size=header_record['header_size']
else:
 first,a=retrieve(0,7);header_size=struct.unpack('<Q',first)[0];raw,b=retrieve(8,7+header_size);header=json.loads(raw);cache.write_text(json.dumps(dict(header=header,header_size=header_size,requests=[a,b],url=url,revision=revision),indent=2)+'\n')
key='language_model.model.embed_tokens.weight';entry=header[key];assert entry['dtype']=='BF16' and entry['shape']==[163840,7168];lo=entry['data_offsets'][0];row_bytes=7168*2;token_ids=sorted(required);dest=DEST/'embedding_rows.pt';receipt=OUT/'embedding_rows.json'
if receipt.exists() and dest.exists():
 old=json.loads(receipt.read_text());assert old['token_ids']==token_ids and old['sha256']==hashlib.sha256(dest.read_bytes()).hexdigest();print('Verified cached trained embeddings');raise SystemExit
jobs=[(t,8+header_size+lo+t*row_bytes) for t in token_ids];vectors=[];receipts=[]
def fetch(job):
 t,start=job;data,rec=retrieve(start,start+row_bytes-1);return t,data,rec
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for i,(t,data,rec) in enumerate(pool.map(fetch,jobs)):
  vectors.append(torch.frombuffer(bytearray(data),dtype=torch.bfloat16).clone());rec['token_id']=t;receipts.append(rec)
  if i%16==0:print('EMBEDDING ROW',i+1,'/',len(jobs),flush=True)
torch.save(dict(token_ids=torch.tensor(token_ids),weights=torch.stack(vectors)),dest)
receipt.write_text(json.dumps(dict(complete=True,token_ids=token_ids,path=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),url=url,revision=revision,header_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),requests=receipts,scope='Exact selected BF16 checkpoint embedding rows; all payload and teacher-forced output ids covered; no random embedding substitution'),indent=2)+'\n');print('TRAINED EMBEDDINGS COMPLETE',flush=True)
