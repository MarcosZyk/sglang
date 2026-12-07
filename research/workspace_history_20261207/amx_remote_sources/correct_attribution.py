from pathlib import Path
import json,hashlib
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system');p=Path('/workspace/research/kda_system/kda_system.cpp');old=p.read_text();needle='src/core/k3_ops.c (MIT).';replacement='src/core/k3_ops.c (Apache-2.0; see LICENSE and NOTICE).';assert old.count(needle)==1
(r/'source_measured.cpp').write_text(old);new=old.replace(needle,replacement);p.write_text(new)
(r/'source_equivalence.json').write_text(json.dumps({'complete':True,'change':'One attribution comment corrected from MIT to Apache-2.0 after retrieving upstream LICENSE/NOTICE. No executable code change, no recompilation or benchmark retuning.','old_sha256':hashlib.sha256(old.encode()).hexdigest(),'new_sha256':hashlib.sha256(new.encode()).hexdigest(),'old_string':needle,'new_string':replacement,'measured_source':'reports/kda_system/source_measured.cpp'},indent=2)+'\n')
p=Path('/workspace/paper/references.bib');p.write_text(p.read_text().replace(', MIT license',', Apache-2.0 license'))
p=Path('/workspace/paper/main.tex');p.write_text(p.read_text().replace("The portable CPU control's MIT license and attribution are included.","The portable CPU control's Apache-2.0 LICENSE, NOTICE and attribution are included.").replace("it is an independent recurrence baseline, not a full reproduction", "it is an independent recurrence baseline, not a full reproduction"))
p=Path('/workspace/research/kda_system/README.md');p.write_text(p.read_text().replace('its MIT LICENSE and function attribution','its Apache-2.0 LICENSE, NOTICE and function attribution'))
p=Path('/workspace/research/kda_system/independent_k3_step.c');s=p.read_text();p.write_text('/* Derived function body from FareedKhan-dev/kimi-k3-in-c, commit\n * 81bb6c23ccee2154bc35cad922588ab66494a9a9 src/core/k3_ops.c.\n * Apache-2.0; see LICENSE.kimi-k3-in-c and NOTICE.kimi-k3-in-c.\n * This standalone body is an attribution/reference copy; compiled copy is in kda_system.cpp.\n */\n'+s)
