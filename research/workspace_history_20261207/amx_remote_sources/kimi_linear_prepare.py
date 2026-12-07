"""Prepare an explicitly dummy CPU integration model and balanced launch metadata."""
from pathlib import Path
import json,shutil
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kimi_linear_e2e';model=root/'models/Kimi-Linear-48B-A3B-Instruct';dummy=report/'dummy_model';dummy.mkdir(exist_ok=True)
c=json.loads((model/'config.json').read_text());c.update(num_hidden_layers=4) # Retain native 256 experts and top-8 CPU routing.
c['linear_attn_config']=dict(c['linear_attn_config']);c['linear_attn_config']['kda_layers']=[1,2,3];c['linear_attn_config']['full_attn_layers']=[4]
(dummy/'config.json').write_text(json.dumps(c,indent=2)+'\n')
for n in ['configuration_kimi.py','generation_config.json','modeling_kimi.py','tokenization_kimi.py','tiktoken.model','tokenizer_config.json','special_tokens_map.json','chat_template.jinja']:
 shutil.copyfile(model/n,dummy/n)
cpus=[]
for i in range(22):
 for start,count in [(8,22),(48,21),(88,21)]:
  if i<count:cpus.append(start+i)
(report/'launch_environment.json').write_text(json.dumps(dict(complete=True,cores=64,cpus=cpus,domain_counts=[22,21,21],model_revision='e1df551a447157d4658b573f9a695d57658590e9',model='moonshotai/Kimi-Linear-48B-A3B-Instruct',dummy_scope='Four-layer/native-256-expert/top-8 random-weight scheduler integration only; not the trained 48B model or quality/latency evidence.'),indent=2)+'\n')
print('BIND',','.join(map(str,cpus)));print('DUMMY CONFIG READY')
