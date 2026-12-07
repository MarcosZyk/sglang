"""Keep the existing selected-layer profiler and save one real MoE input."""
import functools
import importlib.util
import json
import os
from pathlib import Path

import torch

BASE = Path("/workspace/research/kda_system/moe_phase_profile_20261129/plugin/profile_runtime.py")
CONTROL = Path(os.environ["AMX_LAYER_PROFILE_CONTROL"])
CAPTURE = Path("/workspace/research/kda_system/a3b_int8_20261129/results/actual_moe_input_1024.pt")


def install():
    spec = importlib.util.spec_from_file_location("_a3b_int8_base_profile", BASE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.install()
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    original = UnquantizedFusedMoEMethod.forward_cpu

    @functools.wraps(original)
    def capture(self, layer, dispatch_output):
        if getattr(layer, "layer_id", None) == 1 and not CAPTURE.exists():
            control = json.loads(CONTROL.read_text())
            hidden = dispatch_output.hidden_states
            if control.get("phase") == "warmup" and control.get("rep") == 0 and hidden.shape[0] == 1024:
                topk_weights, topk_ids, _ = dispatch_output.topk_output
                CAPTURE.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "hidden": hidden.detach().cpu().contiguous().clone(),
                    "topk_weights": topk_weights.detach().cpu().contiguous().clone(),
                    "topk_ids": topk_ids.detach().cpu().to(torch.int32).contiguous().clone(),
                    "source": {"phase": control.get("phase"), "rep": control.get("rep"),
                               "layer": 1, "tokens": int(hidden.shape[0])},
                }, CAPTURE)
                print(f"A3B_INT8_CAPTURE {CAPTURE}", flush=True)
        return original(self, layer, dispatch_output)

    UnquantizedFusedMoEMethod.forward_cpu = capture
    print("A3B real MoE input capture installed", flush=True)
