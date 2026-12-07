"""Additional clocks, page faults and routing occupancy for length scaling."""
import functools
import importlib.util
from pathlib import Path
import resource
import time

import torch

BASE = Path("/workspace/research/kda_system/moe_workspace_20261129/plugin/profile_runtime.py")
_spec = importlib.util.spec_from_file_location("_scale_audit_base_profile", BASE)
_parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_parent)
_base = _parent._base

def minor_faults():
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt

def current():
    record = _base._CURRENT.get()
    return record if record is not None and _base._ACTIVE_ATTN.get() is not None else None

def attach_projection(self):
    if getattr(self, "_scale_audit_projection_hooks", False):
        return
    for name, module in (("fused_amx", self.fused_qkvbfg_a_proj),
                         ("fg_bmm", self.fused_fg_b_proj)):
        def pre(_module, _inputs, component=name):
            record = current()
            if record is not None:
                record.setdefault("_scale_starts", {})[component] = (
                    time.perf_counter_ns(), minor_faults()
                )
        def post(_module, _inputs, output, component=name):
            record = current()
            if record is None:
                return
            started = record.setdefault("_scale_starts", {}).pop(component, None)
            if started is not None:
                audit = record.setdefault("scale_audit", {})
                audit[component + "_ms"] = (time.perf_counter_ns()-started[0])/1e6
                audit[component + "_minflt"] = minor_faults()-started[1]
                audit[component + "_output_shape"] = list(output.shape)
        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)
    self._scale_audit_projection_hooks = True

def attach_moe(self):
    if getattr(self, "_scale_audit_moe_hooks", False):
        return
    def topk_post(_module, _inputs, output):
        record = current()
        if record is None:
            return
        ids = output.topk_ids.reshape(-1)
        ids = ids[ids >= 0].to(torch.long)
        counts = torch.bincount(ids, minlength=256)
        audit = record.setdefault("scale_audit", {})
        audit["expert_assignments"] = int(ids.numel())
        audit["active_experts"] = int((counts > 0).sum())
        audit["padded_expert_rows_32"] = int(((counts + 31) // 32).sum() * 32)
        audit["max_expert_rows"] = int(counts.max())
    self.mlp.topk.register_forward_hook(topk_post)
    def moe_pre(_module, _inputs):
        record = current()
        if record is not None:
            record.setdefault("_scale_starts", {})["moe"] = (time.perf_counter_ns(), minor_faults())
    def moe_post(_module, _inputs, _output):
        record = current()
        if record is None:
            return
        started = record.setdefault("_scale_starts", {}).pop("moe", None)
        if started is not None:
            record.setdefault("scale_audit", {})["moe_minflt"] = minor_faults()-started[1]
    self.mlp.register_forward_pre_hook(moe_pre)
    self.mlp.register_forward_hook(moe_post)
    self._scale_audit_moe_hooks = True

def install():
    _parent.install()
    from sglang.srt.models import kimi_linear as model
    original_projection = model.KimiDeltaAttention.forward_qkvbfg_fused

    @functools.wraps(original_projection)
    def projection(self, *args, **kwargs):
        record = current()
        if record is None or self is not _base._ACTIVE_ATTN.get():
            return original_projection(self, *args, **kwargs)
        attach_projection(self)
        before = minor_faults()
        result = original_projection(self, *args, **kwargs)
        record.setdefault("scale_audit", {})["input_projection_minflt"] = minor_faults()-before
        return result

    model.KimiDeltaAttention.forward_qkvbfg_fused = projection
    original_operator = torch.ops.kda_gpu_graph_baseline.forward
    def operator(*args, **kwargs):
        record = current()
        if record is None:
            return original_operator(*args, **kwargs)
        before = minor_faults()
        result = original_operator(*args, **kwargs)
        record.setdefault("scale_audit", {})["kda_operator_minflt"] = minor_faults()-before
        return result
    torch.ops.kda_gpu_graph_baseline.forward = operator

    original_layer = model.KimiDecoderLayer.forward
    @functools.wraps(original_layer)
    def layer(self, *args, **kwargs):
        record = _base._CURRENT.get()
        if (record is None or self.self_attn.__class__ is not model.KimiDeltaAttention
                or self.self_attn.layer_idx != _base.SELECTED):
            return original_layer(self, *args, **kwargs)
        before = minor_faults()
        result = original_layer(self, *args, **kwargs)
        record.setdefault("scale_audit", {})["layer_minflt"] = minor_faults()-before
        attach_moe(self)  # Base MoE timing hooks are installed on the first warmup.
        return result
    model.KimiDecoderLayer.forward = layer
    print("A3B scale audit hooks installed", flush=True)
