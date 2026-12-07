"""Opt-in SGLang CPU serving with cooperative KDA prefill A/B."""
import functools
import json
import os
import sys
from pathlib import Path

# OpenMP binds the launcher main thread before SGLang spawns children.
# Restore the allowed balanced mask in every fresh interpreter before Torch loads.
if os.environ.get("AMX_PAPER_CLEAN")=="1":
    os.sched_setaffinity(0,list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(","))))
    import ctypes
    # libnuma caches its allowed CPU mask at library initialization.
    # Load it before libgomp narrows the main thread to OpenMP place 0.
    _clean_numa=ctypes.CDLL("libnuma.so.1")

if os.environ.get("AMX_KDA_COOP_E2E") == "1":
    root = Path("/workspace/research/kda_system")
    sys.path.insert(0, str(root / "allocator_reuse_20261129/pool_plugin"))
    import pool_runtime
    pool = pool_runtime.install_allocator()

    sys.path.insert(0, str(root / "cooperative_head_20261130/e2e"))
    import runtime_coop
    runtime_coop.install()

    sys.path.insert(0, str(root / "paper_clean_20261207"))
    import moe_runtime_clean as moe_runtime
    moe_runtime.install()

    from sglang.srt.models import kimi_linear as model
    plan = json.loads((root / "allocator_reuse_20261129/plan.json").read_text())
    max_tokens = int(os.environ.get("AMX_COOP_MAX_PREFILL_TOKENS", "8192"))
    assert max_tokens >= plan["max_prefill_tokens"]
    original_init = model.KimiLinearForCausalLM.__init__

    @functools.wraps(original_init)
    def init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        assert plan["model"] == "Kimi-Linear-48B-A3B-Instruct"
        assert int(config.hidden_size) == 2304 and int(config.num_hidden_layers) == 27
        for size, count in plan["startup"]:
            pool.reserve(int(size), int(count))
        assert pool.stats()["cached_bytes"] >= plan["reserved_bytes"]
        print("A3B cooperative test activation pool reserved", flush=True)

    model.KimiLinearForCausalLM.__init__ = init
    original_forward = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_forward)
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if forward_batch.forward_mode.name not in ("EXTEND", "DECODE"):
            return original_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        assert int(input_ids.numel()) <= max_tokens
        pool.activate()
        try:
            return original_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            pool.deactivate()

    model.KimiLinearForCausalLM.forward = forward
    print("A3B cooperative test MoE and pool installed", flush=True)

if os.environ.get("AMX_PAPER_CLEAN")=="1":
    sys.path.insert(0,str(Path("/workspace/research/kda_system/paper_clean_20261207")))
    import runtime_clean
    runtime_clean.install()

if os.environ.get("AMX_PAPER_CLEAN")=="1":
    import torch,sgl_kernel
    _clean_native_bind=torch.ops.sgl_kernel.init_cpu_threads_env
    def _clean_bind(cpu_ids):
        # libnuma parses against the calling thread's current allowed mask.
        # Restore it before the unchecked native numa_parse_cpustring call.
        os.sched_setaffinity(0,list(map(int,cpu_ids.split(","))))
        result=_clean_native_bind(cpu_ids)
        ids=list(map(int,cpu_ids.split(",")))
        helper=ctypes.CDLL("/workspace/.cache/torch_extensions/kda_paper_clean_20261207/affinity.so")
        array=(ctypes.c_int*len(ids))(*ids)
        assert helper.bind_ordered(array,len(ids))==0
        return result
    torch.ops.sgl_kernel.init_cpu_threads_env=_clean_bind

if os.environ.get("AMX_PAPER_CLEAN")=="1":
    from sglang.srt.models import kimi_linear as _clean_model
    _clean_init=_clean_model.KimiLinearForCausalLM.__init__
    @functools.wraps(_clean_init)
    def _clean_reserve_init(self,config,*args,**kwargs):
        _clean_init(self,config,*args,**kwargs)
        heads=int(config.linear_attn_config["num_heads"])
        assert heads==32
        tokens=int(os.environ["AMX_COOP_MAX_PREFILL_TOKENS"])
        anchor=torch.empty(1,dtype=torch.uint8)
        self._kda_norm_workspace_heads=heads
        self._clean_graph_workspace_bytes=torch.ops.kda_paper_clean.reserve_forward_workspace(anchor,tokens,heads)
        print("CLEAN_GRAPH_WORKSPACE_RESERVED",tokens,self._clean_graph_workspace_bytes,flush=True)
    _clean_model.KimiLinearForCausalLM.__init__=_clean_reserve_init
