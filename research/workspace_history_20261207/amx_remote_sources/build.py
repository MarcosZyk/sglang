from pathlib import Path
import os,time,hashlib,json
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');os.environ['MAX_JOBS']='2'
import torch
from torch.utils.cpp_extension import load
src=ROOT/'research/kda_system/kda_system.cpp';build=ROOT/'.cache/torch_extensions/kda_system';build.mkdir(parents=True,exist_ok=True);out=ROOT/'reports/kda_system';out.mkdir(exist_ok=True)
start=time.monotonic();load(name='kda_system',sources=[str(src)],extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],build_directory=str(build),is_python_module=False,verbose=True)
(out/'build.json').write_text(json.dumps({'complete':True,'seconds':time.monotonic()-start,'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256((build/'kda_system.so').read_bytes()).hexdigest(),'torch':torch.__version__},indent=2)+'\n')
