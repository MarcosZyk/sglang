"""Freeze exact input IDs and provenance; Docker only."""
from pathlib import Path
import hashlib,json,urllib.request,time
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=HERE/"inputs";OUT.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
def write(p,v):p.write_text(json.dumps(v,separators=(",",":"))+"\n")
old=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
payload=json.loads((old/"payload.json").read_text())
source=next(v["input_ids"] for k,v in payload.items() if k.startswith("L_B1"))
inputs={str(L):(source*((L+len(source)-1)//len(source)))[:L] for L in (1024,2048,4096,8192,16384,32768)}
write(OUT/"prefill_ids.json",inputs)
provenance={"prefill":{"source_length":len(source),"source_sha256":sha((old/"payload.json").read_bytes()),
 "scope":"Existing controlled text replay, repeated beyond 6843 tokens. ServeGen gives geometry, not original production text."}}
def fetch(path,urls):
 if path.exists():return
 failures=[]
 for url in urls:
  for retry in range(2):
   try:
    req=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-Paper/1.0"})
    with urllib.request.urlopen(req,timeout=60) as r:raw=r.read()
    path.write_bytes(raw);write(path.with_suffix(".receipt.json"),{"url":url,"sha256":sha(raw)});return
   except Exception as e:failures.append(repr(e));time.sleep(1)
 raise RuntimeError(failures)
cache=ROOT/".cache/paper_clean_20261207";cache.mkdir(parents=True,exist_ok=True)
dataset=cache/"ShareGPT_V3_unfiltered_cleaned_split.json"
fetch(dataset,["https://hf-mirror.com/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json",
 "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"])
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(ROOT/"models/Kimi-Linear-48B-A3B-Instruct"),trust_remote_code=True,local_files_only=True)
rows=json.loads(dataset.read_text());chosen=[];seen=set()
for index,r in enumerate(rows):
 conv=r.get("conversations",[])
 text=next((x["value"] for x in conv if x.get("from") in ("human","user")),None)
 if not text:continue
 ids=tok.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True)
 if isinstance(ids,dict) or hasattr(ids,"keys"):ids=ids["input_ids"]
 if len(ids)<128:continue
 ids=ids[:128]
 digest=sha(json.dumps(ids,separators=(",",":")).encode())
 if digest in seen:continue
 seen.add(digest);chosen.append({"dataset_index":index,"source_id":r.get("id"),
 "input_ids":ids,"sha256":digest,"original_tokens":len(tok.encode(text,add_special_tokens=False))})
 if len(chosen)==16:break
assert len(chosen)==16 and len(seen)==16
write(OUT/"prompts_b16.json",chosen)
provenance["decode"]={"source":"ShareGPT public real conversations; alternative to unpublished ServeGen prompt text",
 "dataset_receipt":json.loads(dataset.with_suffix(".receipt.json").read_text()),"dataset_rows":len(rows),
 "selection":"First 16 unique eligible first-user chat prompts with >=128 tokens; no latency-based selection"}
natural=cache/"war-and-peace.txt"
fetch(natural,["https://www.gutenberg.org/cache/epub/2600/pg2600.txt"])
text=natural.read_text();start=text.find("BOOK ONE")
assert start>=0
ids=tok.encode(text[start:],add_special_tokens=False)
assert len(ids)>=16384
write(OUT/"natural_ids.json",{"8192":ids[:8192],"16384":ids[:16384]})
provenance["natural"]={"source":"Project Gutenberg #2600 War and Peace, continuous nonrepeated text",
 "receipt":json.loads(natural.with_suffix(".receipt.json").read_text()),"offset":start}
provenance["files_sha256"]={p.name:sha(p.read_bytes()) for p in OUT.glob("*.json") if p.name!="provenance.json"}
write(OUT/"provenance.json",provenance)
print("CLEAN_INPUTS_COMPLETE",provenance,flush=True)
