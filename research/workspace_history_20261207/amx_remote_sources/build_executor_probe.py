"""Build the diagnostic-only executor probe inside Docker on one spare CPU."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
source=R/'research/kda_system/kda_executor_probe.cpp'
primary=R/'.cache/torch_extensions/kda_flow/kda_flow.so'
before=hashlib.sha256(primary.read_bytes()).hexdigest()
os.environ['MAX_JOBS']='1'
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
build=R/'.cache/torch_extensions/kda_executor_probe';build.mkdir(parents=True,exist_ok=True)
load(name='kda_executor_probe',sources=[str(source)],build_directory=str(build),
 extra_cflags=['-O3','-std=c++20','-march=native','-fopenmp'],
 extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
assert hashlib.sha256(primary.read_bytes()).hexdigest()==before
files=[source,R/'research/kda_system/kda_flow_pool.inc',Path(__file__),build/'kda_executor_probe.so']
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 primary_sha256_unchanged=before,
 hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
 scope='Separate observer-controlled diagnostic executor with private namespace; primary library untouched; does not measure KDA operator performance.')
(O/'executor_probe_build.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('EXECUTOR PROBE BUILT; PRIMARY LIBRARY UNCHANGED',flush=True)
