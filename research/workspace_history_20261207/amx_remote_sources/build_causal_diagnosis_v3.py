"""Isolated registration repair. Original math and phase-clock source retained."""
from pathlib import Path
import os,json,hashlib,datetime
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/causal_diagnosis_20261109/kernel_retry_v3'
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
source=R/'research/kda_system/causal_diagnosis_v3.cpp';build=R/'.cache/torch_extensions/causal_diagnosis_v3';build.mkdir(parents=True,exist_ok=True)
load(name='causal_diagnosis_v3',sources=[str(source)],build_directory=str(build),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
files=[Path(__file__),source,build/'causal_diagnosis_v3.so']
(O/'build.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},scope='Only scalar-only dispatch op registration is repaired: catch-all implementation, CPU forward unchanged. No original source or binary overwritten.'),indent=2)+'\n')
print('V3 REGISTRATION BUILT',flush=True)
