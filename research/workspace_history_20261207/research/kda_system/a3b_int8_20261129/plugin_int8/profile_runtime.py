"""Switch only layer-1 prefill routed MoE between original BF16 and AMX W8A8."""
import functools
import importlib.util
import json
import os
from pathlib import Path

import torch

BASE = Path("/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/profile_plugin/profile_runtime.py")
CONTROL = Path(os.environ["AMX_LAYER_PROFILE_CONTROL"])
PACKED = Path("/workspace/research/kda_system/a3b_int8_20261129/results/a3b_layer1_w8a8_packed.pt")


def install():
    spec = importlib.util.spec_from_file_location("_a3b_int8_layer_base_profile", BASE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.install()
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.layers.amx_utils import CPUQuantMethod
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
    from sglang.srt.layers.moe.topk import apply_topk_weights_cpu
    original = UnquantizedFusedMoEMethod.forward_cpu
    packed = None

    @functools.wraps(original)
    def selected(self, layer, dispatch_output):
        nonlocal packed
        record = base._CURRENT.get()
        if getattr(layer, "layer_id", None) != 1 or record is None:
            return original(self, layer, dispatch_output)
        if packed is None:
            packed = torch.load(str(PACKED), map_location="cpu", weights_only=True, mmap=True)
            assert packed["w13"].dtype == torch.int8
            assert packed["w2"].dtype == torch.int8
            assert packed["w13"].shape[0] == layer.w13_weight.shape[0]
        control = json.loads(CONTROL.read_text())
        variant = control.get("variant", "A")
        record["moe_precision_variant"] = variant
        if variant != "B":
            return original(self, layer, dispatch_output)
        assert self.moe_runner_config.activation == "silu"
        assert getattr(layer, "w13_weight_bias", None) is None
        assert getattr(layer, "w2_weight_bias", None) is None
        x = dispatch_output.hidden_states
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        x, topk_weights = apply_topk_weights_cpu(
            self.moe_runner_config.apply_router_weight_on_input, topk_weights, x
        )
        output = torch.ops.sgl_kernel.fused_experts_cpu(
            x, packed["w13"], packed["w2"], topk_weights, topk_ids,
            False, CPUQuantMethod.INT8_W8A8,
            packed["w13_scale"], packed["w2_scale"],
            None, None, None, None, None,
            layer.moe_runner_config.gemm1_alpha,
            layer.moe_runner_config.gemm1_clamp_limit,
            True, self.moe_runner_config.activation,
        )
        record["moe_cpu_calls"] += 1
        return StandardCombineInput(hidden_states=output)

    UnquantizedFusedMoEMethod.forward_cpu = selected
    print("A3B selected layer AMX INT8 MoE A/B installed", flush=True)
