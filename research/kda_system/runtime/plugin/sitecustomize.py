"""Opt-in current AMX KDA serving package."""
import os
if os.environ.get("AMX_KDA_ENABLED") == "1":
    import ctypes
    import functools
    import json
    import sys
    from pathlib import Path
    package = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(package))
    cpus = list(map(int, os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
    os.sched_setaffinity(0, cpus)
    _numa = ctypes.CDLL("libnuma.so.1")
    from runtime import pool, moe, serving
    from runtime.paths import BUILD
    allocator = pool.install_allocator()
    moe.install()
    serving.install()
    if os.environ.get("AMX_DECODE_DIAGNOSTICS") == "1":
        sys.path.insert(0,str(package / "bench"))
        from diagnose_decode import install as install_decode_diagnostics
        install_decode_diagnostics()
    if os.environ.get("AMX_DECODE_COST_DIAGNOSTICS") == "1":
        sys.path.insert(0,str(package / "bench"))
        from diagnose_decode_cost import install as install_decode_cost
        install_decode_cost()
    if os.environ.get("AMX_DECODE_DESIGN_DIAGNOSTICS") == "1":
        sys.path.insert(0,str(package / "bench"))
        from diagnose_decode_design import install as install_decode_design
        install_decode_design()
    import torch
    import sgl_kernel
    native_bind = torch.ops.sgl_kernel.init_cpu_threads_env
    affinity = ctypes.CDLL(str(BUILD / "affinity/affinity.so"))
    def bind(cpu_ids):
        ids = list(map(int, cpu_ids.split(",")))
        os.sched_setaffinity(0, ids)
        result = native_bind(cpu_ids)
        array = (ctypes.c_int * len(ids))(*ids)
        assert affinity.bind_ordered(array, len(ids)) == 0
        return result
    torch.ops.sgl_kernel.init_cpu_threads_env = bind
    from sglang.srt.models import kimi_linear as model
    plan = json.loads((package / "inputs/activation_plan.json").read_text())
    max_tokens = int(os.environ["AMX_COOP_MAX_PREFILL_TOKENS"])
    assert max_tokens >= plan["max_prefill_tokens"]
    original_init = model.KimiLinearForCausalLM.__init__
    @functools.wraps(original_init)
    def init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        assert plan["model"] == "Kimi-Linear-48B-A3B-Instruct"
        assert config.hidden_size == 2304 and config.num_hidden_layers == 27
        assert config.linear_attn_config["num_heads"] == 32
        for size, count in plan["startup"]:
            allocator.reserve(int(size), int(count))
        assert allocator.stats()["cached_bytes"] >= plan["reserved_bytes"]
        self._clean_graph_workspace_bytes = torch.ops.kda_paper_balanced_20261207.reserve_forward_workspace(
            torch.empty(1, dtype=torch.uint8), max_tokens, 32
        )
    model.KimiLinearForCausalLM.__init__ = init
    original_forward = model.KimiLinearForCausalLM.forward
    @functools.wraps(original_forward)
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        assert forward_batch.forward_mode.name in ("EXTEND", "DECODE")
        assert input_ids.numel() <= max_tokens
        allocator.activate()
        try:
            return original_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            allocator.deactivate()
    model.KimiLinearForCausalLM.forward = forward
