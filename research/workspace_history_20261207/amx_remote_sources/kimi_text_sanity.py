"""Additional ordinary text-response sanity checks; not a model accuracy suite."""
from pathlib import Path
import json,re,time,urllib.request
assert Path('/.dockerenv').exists()
records=[]
for label,prompt,expected in [
 ('multiplication','What is 7 times 8? Reply with only the number.','56'),
 ('division','What is 120 divided by 5? Reply with only the number.','24'),
 ('chinese_summary','请用一句话概括以下内容，不要添加额外信息：小李周一在北京参加会议，周二乘火车前往上海。',['北京','上海','周一','周二']),
]:
 payload=dict(model='kimi-linear-48b-a3b',messages=[dict(role='system',content='You are a helpful assistant provided by Moonshot-AI.'),dict(role='user',content=prompt)],max_tokens=64,temperature=0)
 start=time.perf_counter()
 with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:30000/v1/chat/completions',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'}),timeout=60) as response:result=json.load(response)
 text=result['choices'][0]['message']['content'];passed=bool(re.fullmatch(r'\W*'+expected+r'\W*',text)) if isinstance(expected,str) else all(s in text for s in expected)
 records.append(dict(label=label,prompt=prompt,expected=expected,text=text,passed=passed,e2e_s=time.perf_counter()-start,raw=result))
 print('TEXT SANITY',label,passed,repr(text),flush=True)
record=dict(complete=True,cases=records,scope='Three additional deterministic short text sanity checks after the 128K request, including a controlled Chinese summary; not benchmark accuracy or baseline equivalence')
Path('/workspace/reports/kimi_linear_e2e/text_sanity.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
