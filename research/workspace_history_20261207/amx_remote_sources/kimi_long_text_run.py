"""A full trained-model 128K-input/512-output text check after core timing is idle."""
from pathlib import Path
import os,subprocess,sys,time,json
assert Path('/.dockerenv').exists()
report=Path('/workspace/reports/kimi_linear_e2e')
while not (report/'text_core_c96_r1.json').exists():time.sleep(15)
assert json.loads((report/'text_core_c96_r1.json').read_text())['complete']
print('START FULL MODEL PURE TEXT: 131072 input, 512 output tokens',flush=True)
subprocess.run([sys.executable,'research/kda_system/kimi_text_e2e.py','--skip-chat','--lengths','131072','--max-new','512','--tag','long128k'],cwd='/workspace',env=dict(os.environ,LD_PRELOAD=''),check=True)
