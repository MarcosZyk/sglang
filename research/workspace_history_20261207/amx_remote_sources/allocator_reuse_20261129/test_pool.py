"""Isolated allocation, address, page fault, concurrency and budget checks."""
from pathlib import Path
import gc
import importlib.util
import resource
from concurrent.futures import ThreadPoolExecutor
import torch

assert Path('/.dockerenv').exists()
path = Path('/workspace/.cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so')
spec = importlib.util.spec_from_file_location('cpu_activation_pool_20261129', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.install(1 << 20, 128 << 20)
assert not module.stats()['enabled']
# Preserve the ordinary model-load path while inactive.
t = torch.empty(2 << 20, dtype=torch.uint8)
t.fill_(1)
del t
module.reserve(8 << 20, 1)
module.reserve(16 << 20, 1)
module.activate()
pages = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_minflt
a = torch.empty(8 << 20, dtype=torch.uint8)
p0 = pages()
a.fill_(7)
p1 = pages()
addr = a.data_ptr()
assert (p1 - p0) <= 8, (p0, p1)
del a
gc.collect()
b = torch.empty(8 << 20, dtype=torch.uint8)
assert b.data_ptr() == addr
b.fill_(9)
assert int(b[0]) == 9 and int(b[-1]) == 9
del b
gc.collect()
# Simultaneously live tensors must never alias.
def allocate_and_fill(i):
    x = torch.empty(3 << 20, dtype=torch.uint8)
    x.fill_(i)
    return x
with ThreadPoolExecutor(max_workers=4) as ex:
    xs = list(ex.map(allocate_and_fill, (1, 2, 3, 4)))
assert len({x.data_ptr() for x in xs}) == 4
assert [int(x[0]) for x in xs] == [1, 2, 3, 4]
del xs
gc.collect()
# A block larger than the cache budget must be freed on release.
large = torch.empty(160 << 20, dtype=torch.uint8)
large.fill_(3)
del large
gc.collect()
try:
    module.reserve(200 << 20, 1)
except RuntimeError:
    pass
else:
    raise AssertionError('reserve must enforce the cache budget')
module.deactivate()
assert not module.stats()['enabled']
stats = module.stats()
assert stats['cached_bytes'] <= stats['max_cached_bytes'], stats
assert stats['live_bytes'] == 0, stats
assert stats['hits'] >= 2, stats
print('POOL_TEST_OK', dict(stats), flush=True)
