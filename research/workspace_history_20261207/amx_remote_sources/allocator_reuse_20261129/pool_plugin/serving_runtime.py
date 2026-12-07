"""A3B serving with startup activation reuse and no profiling hooks."""
import functools
import json
import os
from pathlib import Path
import sys

from pool_runtime import POOL

PLAN = Path(os.environ.get("AMX_POOL_PLAN_FILE", "/workspace/research/kda_system/allocator_reuse_20261129/plan.json"))

def install():
    assert POOL is not None and PLAN.is_file()
    base = Path("/workspace/research/kda_system")
    sys.path.insert(0, str(base / "gpu_graph_cpu_baseline_20261128"))
    import unified_runtime_baseline
    unified_runtime_baseline.install()
    sys.path.insert(0, str(base / "moe_workspace_20261129"))
    import runtime
    runtime.install()
    from sglang.srt.models import kimi_linear as model

    original_init = model.KimiLinearForCausalLM.__init__

    @functools.wraps(original_init)
    def init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        plan = json.loads(PLAN.read_text())
        assert plan["model"] == "Kimi-Linear-48B-A3B-Instruct"
        assert int(config.hidden_size) == 2304 and int(config.num_hidden_layers) == 27
        assert int(config.n_routed_experts) == 256
        added = sum(POOL.reserve(int(size), int(count)) for size, count in plan["startup"])
        assert POOL.stats()["cached_bytes"] >= plan["reserved_bytes"]
        print(f"A3B serving pool reserved {added/1048576:.1f} MiB before weight load", flush=True)

    model.KimiLinearForCausalLM.__init__ = init
    original_forward = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_forward)
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if forward_batch.forward_mode.name != "EXTEND":
            return original_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        assert int(input_ids.numel()) <= json.loads(PLAN.read_text())["max_prefill_tokens"]
        POOL.activate()
        try:
            return original_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            POOL.deactivate()

    model.KimiLinearForCausalLM.forward = forward
    print("A3B serving pool installed without profile hooks", flush=True)
