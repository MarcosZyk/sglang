"""Docker OpenMP selection; no Torch import before loader configuration."""
from pathlib import Path
IOMP=Path("/opt/.venv/lib/libiomp5.so")
def configure(env,cpus,runtime):
    if runtime not in ("gomp","iomp"):raise ValueError(runtime)
    for key in tuple(env):
        if key.startswith("KMP_"):env.pop(key)
    env["LD_PRELOAD"]=""
    env["OMP_DYNAMIC"]="FALSE"
    if runtime=="iomp":
        if not IOMP.is_file():raise FileNotFoundError(IOMP)
        env.update(LD_PRELOAD=str(IOMP),KMP_AFFINITY="disabled",
            KMP_HOT_TEAMS_MAX_LEVEL="1",KMP_HOT_TEAMS_MODE="0")
        # Explicit bind_ordered supplies affinity. MODE=0 returns inactive
        # workers to the reusable pool; MODE=1 conflicts with strict thread_limit.
    return env
def pin(cpus,build):
    import ctypes
    lib=ctypes.CDLL(str(build/"affinity/affinity.so"))
    ids=(ctypes.c_int*len(cpus))(*cpus)
    assert lib.bind_ordered(ids,len(cpus))==0
