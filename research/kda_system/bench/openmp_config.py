"""Docker OpenMP selection; no Torch import before loader configuration."""
from pathlib import Path
IOMP=Path("/opt/.venv/lib/libiomp5.so")
def configure(env,cpus,runtime,barrier_pattern=None,hot_team_mode=0,hot_team_levels=1):
    if runtime not in ("gomp","iomp"):raise ValueError(runtime)
    for key in tuple(env):
        if key.startswith("KMP_"):env.pop(key)
    env["LD_PRELOAD"]=""
    env["OMP_DYNAMIC"]="FALSE"
    if runtime=="iomp":
        if not IOMP.is_file():raise FileNotFoundError(IOMP)
        env.update(LD_PRELOAD=str(IOMP),KMP_AFFINITY="disabled",
            KMP_HOT_TEAMS_MAX_LEVEL=str(hot_team_levels),KMP_HOT_TEAMS_MODE=str(hot_team_mode))
        assert hot_team_levels in (1,2)
        assert hot_team_mode in (0,1)
        # Explicit bind_ordered supplies affinity. MODE=0 returns inactive
        # workers to the reusable pool; MODE=1 conflicts with strict thread_limit.
    if barrier_pattern is not None:
        assert runtime=="iomp" and barrier_pattern in ("hyper","dist","linear")
        env["KMP_FORKJOIN_BARRIER_PATTERN"]=barrier_pattern+","+barrier_pattern
        env["KMP_PLAIN_BARRIER_PATTERN"]=barrier_pattern+","+barrier_pattern
    return env
def pin(cpus,build):
    import ctypes
    lib=ctypes.CDLL(str(build/"affinity/affinity.so"))
    ids=(ctypes.c_int*len(cpus))(*cpus)
    assert lib.bind_ordered(ids,len(cpus))==0
