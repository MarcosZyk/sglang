"""Load the compiled CPU allocator into the model runner process."""
from pathlib import Path
import importlib.util
import os
import torch

BINARY = Path('/workspace/.cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so')
POOL = None

def install_allocator():
    global POOL
    if POOL is not None:
        return POOL
    assert Path('/.dockerenv').exists() and BINARY.is_file()
    spec = importlib.util.spec_from_file_location('cpu_activation_pool_20261129', BINARY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    maximum = int(os.environ.get('AMX_POOL_MAX_BYTES', str(2 << 30)))
    assert module.install(1 << 20, maximum)
    POOL = module
    return module
