"""Compare original and reusable MoE outputs at every routed layer in real prefill."""
import contextvars
import functools
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path("/workspace")
CONTROL = Path(os.environ["AMX_MOE_SHADOW_CONTROL"])
TRACE = Path(os.environ["AMX_MOE_SHADOW_TRACE"])
_LAYER = contextvars.ContextVar("shadow_moe_layer", default=None)
PATTERNS = ((0x55555555, 85), (-1431655766, -86))


def install():
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"))
    import unified_runtime_baseline
    unified_runtime_baseline.install()
    original_op = torch.ops.sgl_kernel.fused_experts_cpu

    sys.path.insert(0, str(ROOT / "research/kda_system/moe_workspace_20261129"))
    import runtime
    runtime.install()
    candidate_dispatch = torch.ops.sgl_kernel.fused_experts_cpu

    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    original_forward_cpu = UnquantizedFusedMoEMethod.forward_cpu

    @functools.wraps(original_forward_cpu)
    def forward_cpu(self, layer, dispatch_output):
        token = _LAYER.set(getattr(layer, "layer_id", None))
        try:
            return original_forward_cpu(self, layer, dispatch_output)
        finally:
            _LAYER.reset(token)

    UnquantizedFusedMoEMethod.forward_cpu = forward_cpu

    def shadow(*args, **kwargs):
        if runtime._VARIANT.get() not in ("B", "candidate"):
            return candidate_dispatch(*args, **kwargs)
        if kwargs or len(args) != 18:
            raise RuntimeError("Shadow check requires the A3B 18-argument routed MoE path")
        layer_id = _LAYER.get()
        if layer_id is None:
            raise RuntimeError("Could not identify routed MoE layer")
        arena = runtime._ACTIVE.get()
        if arena is None:
            raise RuntimeError("No model-owned workspace in shadow check")
        x, w1, w2, topk_weights, topk_ids = args[:5]
        if x.dtype != torch.bfloat16 or int(args[6]) != 0 or args[5] or not args[16]:
            raise RuntimeError("Shadow check expected non-inplace BF16 packed MoE")
        if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
            raise RuntimeError("Unexpected real MoE geometry")
        x_before = x.clone()
        weights_before = topk_weights.clone()
        ids_before = topk_ids.clone()
        reference = original_op(*args)
        checks = []
        result = None
        for ids_poison, data_poison in PATTERNS:
            arena.ids.fill_(ids_poison)
            arena.data.fill_(data_poison)
            result = candidate_dispatch(*args)
            equal = torch.equal(reference, result)
            max_abs = 0.0 if equal else float((reference.float() - result.float()).abs().max())
            checks.append(dict(
                ids_poison=ids_poison, data_poison=data_poison,
                bitwise_equal=bool(equal), max_abs=max_abs,
            ))
            if not equal:
                break
        inputs_unchanged = (
            torch.equal(x, x_before)
            and torch.equal(topk_weights, weights_before)
            and torch.equal(topk_ids, ids_before)
        )
        control = json.loads(CONTROL.read_text())
        record = dict(
            control=control, layer_id=int(layer_id),
            hidden_shape=list(x.shape), hidden_dtype=str(x.dtype),
            w1_shape=list(w1.shape), w2_shape=list(w2.shape),
            topk_shape=list(topk_ids.shape), topk_dtype=str(topk_ids.dtype),
            unique_experts=int(torch.unique(topk_ids).numel()),
            output_shape=list(reference.shape), output_dtype=str(reference.dtype),
            reference_candidate_storage_distinct=reference.data_ptr() != result.data_ptr(),
            inputs_unchanged=bool(inputs_unchanged),
            checks=checks, reserve_count=arena.reserve_count,
            data_ptr=arena.data_ptr, ids_ptr=arena.ids_ptr,
        )
        with TRACE.open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        if not all(c["bitwise_equal"] for c in checks):
            raise AssertionError(f"MoE output mismatch: {record}")
        if not inputs_unchanged or not record["reference_candidate_storage_distinct"]:
            raise AssertionError(f"MoE input mutation or output alias: {record}")
        return result

    torch.ops.sgl_kernel.fused_experts_cpu = shadow
    print("A3B real-serving MoE shadow check installed", flush=True)
