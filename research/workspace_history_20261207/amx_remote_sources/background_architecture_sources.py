"""Retrieve the NVIDIA architectural reference for the background schematic.

Runs only inside Docker, preserves a local source copy and retry receipt. Intel
AMX details use the already retrieved ISA reference. No model/benchmark is run.
"""
from pathlib import Path
import hashlib
import json
import time
import urllib.request

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root=Path('/workspace')
r=root/'reports/kda_system/background_architecture'
r.mkdir(parents=True,exist_ok=True)
url='https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html'
p=r/'cuda_programming_model.html'
attempts=[]
if not p.exists() or p.stat().st_size<10000:
    for attempt in range(3):
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(request,timeout=25) as response:
                raw=response.read()
                attempts.append({'attempt':attempt+1,'status':response.status,'final_url':response.url,'bytes':len(raw)})
            assert len(raw)>10000
            p.write_bytes(raw)
            break
        except Exception as exc:
            attempts.append({'attempt':attempt+1,'error':str(exc)})
            if attempt<2:time.sleep(2)
intel=root/'reports/kda_system/architecture_review/intel_isa_extensions.txt'
chorus=root/'reports/kda_system/architecture_review/chorus.txt'
receipt={'complete':p.exists() and p.stat().st_size>10000,'url':url,'attempts':attempts,
         'sources':{str(q.relative_to(root)):hashlib.sha256(q.read_bytes()).hexdigest()
                    for q in (p,intel,chorus) if q.exists()},
         'scope':'Background architectural schematic only; no GPU measurements, peak compute comparison or unconditional AMX/AVX serialization claim.'}
(r/'sources.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
