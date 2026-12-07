"""Build the bounded CPU activation allocator inside the A3B Docker image."""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

assert Path('/.dockerenv').exists()
root = Path('/workspace')
here = root / 'research/kda_system/allocator_reuse_20261129'
build = root / '.cache/torch_extensions/cpu_activation_pool_20261129'
build.mkdir(parents=True, exist_ok=True)
module = load(name='cpu_activation_pool_20261129', sources=[str(here / 'cpu_pool.cpp')], build_directory=str(build), extra_cflags=['-O2', '-std=c++20'], verbose=True)
print('POOL_BINARY', module.__file__, flush=True)
