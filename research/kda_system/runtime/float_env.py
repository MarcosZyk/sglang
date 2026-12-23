"""Uniform FTZ/DAZ for the actual OpenMP workers; control is outside model clocks."""
import os
from .paths import BUILD
import torch
OP=None
def install():
    global OP
    torch.ops.load_library(str(BUILD/os.environ.get("AMX_FLOAT_ENV_DIRECTORY","kda_float_env")/"kda_float_env.so"))
    OP=torch.ops.kda_float_env
def check(rows,enabled):
    requested=list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
    assert [r[0] for r in rows]==requested and all(r[1]==1 and r[3]==len(requested) for r in rows),rows
    assert all((r[2]&0x8040)==(0x8040 if enabled else 0) for r in rows),("worker FTZ/DAZ mismatch",enabled,rows)
def prepare(enabled):
    rows=OP.set(bool(enabled)).tolist()
    check(rows,enabled)
    return rows
def audit(enabled):
    rows=OP.probe().tolist()
    check(rows,enabled)
    return rows
