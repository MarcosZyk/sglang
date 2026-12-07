"""Explicit core-scaling study on the existing serving route."""
import os,runpy,sys
from pathlib import Path
if os.environ.get("AMX_CORE_SCALING")=="1":
 root=Path("/workspace/research/kda_system")
 requested_cpus=sorted(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
 # Child processes can inherit the parent's one-CPU mask. Restore before library initialization.
 os.sched_setaffinity(0,requested_cpus)
 import torch
 os.sched_setaffinity(0,requested_cpus)
 import sgl_kernel
 runpy.run_path(str(root/"cooperative_head_20261130/e2e/plugin/sitecustomize.py"))
 sys.path.insert(0,str(root/"core_scaling_20261204"))
 import importlib.util
 spec=importlib.util.spec_from_file_location("core_scaling_runtime",root/"core_scaling_20261204/runtime.py")
 study_runtime=importlib.util.module_from_spec(spec)
 sys.modules[spec.name]=study_runtime
 spec.loader.exec_module(study_runtime)
 study_runtime.install()
 # Wrap Python bootstrap, preserving native torch.ops packets for Torch's operator discovery.
 from sglang.srt.distributed import bootstrap
 original_cpu_bootstrap=bootstrap._init_cpu_threads_env
 def restored_cpu_bootstrap(*args,**kwargs):
  os.sched_setaffinity(0,requested_cpus)
  return original_cpu_bootstrap(*args,**kwargs)
 bootstrap._init_cpu_threads_env=restored_cpu_bootstrap
