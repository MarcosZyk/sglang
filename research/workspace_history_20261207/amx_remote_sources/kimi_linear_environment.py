"""Read-only, offline container/environment provenance inspection; Docker only."""
from pathlib import Path
import hashlib, importlib.metadata, importlib.util, json, os, subprocess
assert Path('/.dockerenv').exists()
root = Path('/workspace'); out = root / 'reports/kimi_linear_e2e'
sglang = Path(importlib.util.find_spec('sglang').origin).parent
limits = {}
for group, alternatives in {
 'limit_bytes': ['/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'],
 'usage_bytes': ['/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes'],
}.items():
 for name in alternatives:
  if Path(name).exists(): limits[group] = dict(path=name, value=Path(name).read_text().strip()); break
versions = {}
for name in ['sglang', 'sgl-kernel', 'torch', 'transformers', 'triton']:
 try: versions[name] = importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError: versions[name] = None
from sglang.version import __version__ as sglang_version
from sgl_kernel.version import __version__ as kernel_version
versions['sglang'] = sglang_version
versions['sgl-kernel'] = kernel_version
sources = {}
for name in ['srt/models/kimi_linear.py', 'srt/layers/attention/linear/kda_backend.py', 'srt/layers/amx_utils.py']:
 p = sglang/name
 sources[name] = dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
repositories = {}
for name in ['/opt/sglang', '/workspace/sglang', '/workspace/third_party/sglang']:
 if (Path(name)/'.git').exists():
  p = subprocess.run(['git', '-C', name, 'rev-parse', 'HEAD'], capture_output=True, text=True)
  repositories[name] = dict(exit=p.returncode, commit=p.stdout.strip())
metadata = json.loads((out/'metadata_hf-mirror.com.json').read_text())
record = dict(
 docker=True, sglang_root=str(sglang), versions=versions, installed_sources=sources,
 parent_playground_provenance=json.loads((root/'reports/upstream.json').read_text()),
 repositories=repositories, limits=limits, affinity=sorted(os.sched_getaffinity(0)),
 runtime_environment={name: os.environ.get(name) for name in ['LD_PRELOAD', 'OMP_NUM_THREADS', 'SGLANG_CPU_OMP_THREADS_BIND', 'HF_HUB_OFFLINE', 'SGLANG_USE_CPU_ENGINE']},
 model=dict(repo=metadata['id'], revision=metadata['sha'], endpoint='https://hf-mirror.com'),
 image=dict(id='sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503', name='amx-kimi-linear:cpu-reviewed'),
 container=dict(id='bc6dee6c5005f35a55700dd4f7703b6b69f5b85877b4bc3961b38c0c80338ff9', name='amx-kimi-linear', cpuset='8-29,48-68,88-108', domain_counts=[22,21,21], memory_bytes=171798691840, memory_swap_bytes=171798691840, shm_bytes=8589934592, host_port='127.0.0.1:30180'),
 note='48B total weights remain resident regardless of 3B activated routing. Affinity does not isolate cores. Environment inspection, not inference evidence.')
(out/'environment.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record, indent=2))
