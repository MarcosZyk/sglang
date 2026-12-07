"""Isolated three-arm A3B KDA latency study on the existing cooperative graph."""
import ctypes
import contextvars
import functools
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path("/workspace")
CONTROL = Path(os.environ["AMX_HEAD_ABLATION_CONTROL"])
TRACE = Path(os.environ["AMX_HEAD_ABLATION_TRACE"])
SELECTED_LAYER = 1
VARIANTS = {"Legacy":1,"Base":1,"Row1":1,"Alg2":1,"FuseRow1":1,"FuseAlg2":1}
PHASES = ("prepare", "short_conv", "gate_beta", "recurrence", "gated_norm")
_CURRENT = contextvars.ContextVar("head_ablation_record", default=None)
_ACTIVE_ATTN = contextvars.ContextVar("head_ablation_attention", default=None)
_HOOKED = set()
_WORKERS = None
def verify_workers():
    global _WORKERS
    requested=list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
    n=len(requested);lib=ctypes.CDLL(str(ROOT/".cache/affinity_probe/probe.so"))
    a=(ctypes.c_int*n)();b=(ctypes.c_int*n)();lib.probe(a,b,ctypes.c_int(n))
    assert sorted(a)==sorted(requested) and all(c==1 for c in b),(list(a),list(b),requested)
    _WORKERS={"worker_cpus":list(a),"worker_affinity_counts":list(b),"threads":torch.get_num_threads(),
        "OMP_WAIT_POLICY":os.environ.get("OMP_WAIT_POLICY","unset(runtime default)")}
    assert _WORKERS["threads"]==n==64


def _control():
    value = json.loads(CONTROL.read_text())
    assert value["variant"] in VARIANTS, value
    return value


def _measure_projection(original):
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or not record["detail"] or self is not _ACTIVE_ATTN.get():
            return original(self, *args, **kwargs)
        started = time.perf_counter_ns()
        result = original(self, *args, **kwargs)
        record["attention_ns"]["input_projection"] += time.perf_counter_ns() - started
        return result
    return wrapped


def _install_moe_hooks(layer):
    if id(layer.mlp) in _HOOKED:
        return
    for name, attr in (
        ("shared_experts", "shared_experts"),
        ("router_projection", "gate"),
        ("routing_topk", "topk"),
        ("routed_experts", "experts"),
    ):
        module = getattr(layer.mlp, attr, None)
        if module is None or not isinstance(module, torch.nn.Module):
            continue

        def pre(_module, _inputs, component=name):
            record = _CURRENT.get()
            if record is not None and record["detail"]:
                record["_moe_starts"][component] = time.perf_counter_ns()

        def post(_module, _inputs, _output, component=name):
            record = _CURRENT.get()
            if record is None or not record["detail"]:
                return
            started = record["_moe_starts"].pop(component, None)
            if started is not None:
                record["moe_ns"][component] += time.perf_counter_ns() - started

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)
    _HOOKED.add(id(layer.mlp))


def install():
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"))
    import runtime_ab as base
    from sglang.srt.models import kimi_linear as model
    from sglang.srt.layers.linear import RowParallelLinear

    observer = False
    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so"))
    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_three_step_20261202/kda_three_step_20261202.so"))
    graph = torch.ops.kda_three_step
    import decode_route
    base.variant = lambda: 1
    legacy_forward = torch.ops.kda_graph_ab_v2.forward
    prefill_forward = graph.forward

    def operator(*args, **kwargs):
        if kwargs or len(args)!=20:
            raise RuntimeError("Expected 20 positional graph arguments")
        record = _CURRENT.get()
        control = _control()
        name = control["variant"]
        values = list(args)
        decode = bool(values[-3])
        detail = bool(record and record["detail"])
        started = time.perf_counter_ns()
        if not decode:
            values[-2] = 3
            values[-1] = record is not None
            output, times = prefill_forward(*values)
        elif name=="Legacy":
            values[-2] = 1
            values[-1] = detail
            output, times = legacy_forward(*values)
        else:
            output, native_times = decode_route.forward(values,name,detail)
            times = None
            if native_times is not None:
                prepare=(time.perf_counter_ns()-started)/1e6-float(native_times[3])
                # Stage2 includes normalization and gate. Not recurrence-only.
                times=torch.tensor([max(0.,prepare),float(native_times[0]),0.,
                                    float(native_times[1]),float(native_times[2])])
        elapsed = (time.perf_counter_ns()-started)/1e6
        if record is not None:
            record["operator_wall_ms"] += elapsed
            record["operator_calls"] += 1
            record["decode_workspace_counters"] = dict(decode_route.COUNTERS)
            record["decode_timing_boundary"] = ("complete_operator_only" if decode and not detail
                else "staged_operator_diagnostic" if decode else "prefill_recurrence")
            if times is not None:
                for name,value in zip(PHASES,times.tolist()):
                    record["operator_phase_ms"][name] += float(value)
        return output, times

    torch.ops.kda_graph_ab_v2.forward = operator
    torch.ops.kda_graph_ab_v2.reserve_forward_workspace = graph.reserve_forward_workspace

    model.KimiDeltaAttention.forward_qkvbfg_fused = _measure_projection(
        model.KimiDeltaAttention.forward_qkvbfg_fused
    )
    model.KimiDeltaAttention.forward_qkvbfg = _measure_projection(
        model.KimiDeltaAttention.forward_qkvbfg
    )

    original_attention = model.KimiDeltaAttention.forward

    @functools.wraps(original_attention)
    def attention(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or not record["detail"] or self is not _ACTIVE_ATTN.get():
            return original_attention(self, *args, **kwargs)
        started = time.perf_counter_ns()
        result = original_attention(self, *args, **kwargs)
        record["attention_ns"]["total"] += time.perf_counter_ns() - started
        return result

    model.KimiDeltaAttention.forward = attention
    original_proj = RowParallelLinear.forward

    @functools.wraps(original_proj)
    def projection(self, *args, **kwargs):
        record = _CURRENT.get()
        active = _ACTIVE_ATTN.get()
        if record is None or not record["detail"] or active is None or self is not active.o_proj:
            return original_proj(self, *args, **kwargs)
        started = time.perf_counter_ns()
        result = original_proj(self, *args, **kwargs)
        record["attention_ns"]["output_projection"] += time.perf_counter_ns() - started
        return result

    RowParallelLinear.forward = projection
    original_layer = model.KimiDecoderLayer.forward

    @functools.wraps(original_layer)
    def layer(self, positions, hidden_states, forward_batch, zero_allocator):
        if getattr(self.self_attn, "layer_idx", -1) != SELECTED_LAYER:
            return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
        if _WORKERS is None:verify_workers()
        control = _control()
        record = {
            "workers":_WORKERS,
            "case": control["case"],
            "phase": control["phase"],
            "arm": control.get("arm"),
            "variant": control["variant"],
            "detail": bool(control.get("detail", False)),
            "mode": forward_batch.forward_mode.name,
            "tokens": int(positions.numel()),
            "batch_size": int(forward_batch.batch_size),
            "layer_id": SELECTED_LAYER,
            "operator_calls": 0,
            "operator_wall_ms": 0.0,
            "operator_phase_ms": {name: 0.0 for name in PHASES},
            "layer_ns": {name: 0 for name in (
                "attention_prepare", "attention", "attention_finish",
                "ffn_prepare", "moe", "ffn_finish"
            )},
            "attention_ns": {name: 0 for name in (
                "input_projection", "output_projection", "total"
            )},
            "moe_ns": {name: 0 for name in (
                "shared_experts", "router_projection", "routing_topk", "routed_experts"
            )},
            "_moe_starts": {},
        }
        active_token = _ACTIVE_ATTN.set(self.self_attn)
        record_token = _CURRENT.set(record)
        started = time.perf_counter_ns()
        try:
            if not record["detail"]:
                return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
            _install_moe_hooks(self)
            for key, action in (
                ("attention_prepare", lambda x: self.attn_boundary.prepare(x, forward_batch)),
                ("attention", lambda x: self.self_attn(
                    hidden_states=x, positions=positions,
                    forward_batch=forward_batch, zero_allocator=zero_allocator)),
                ("attention_finish", lambda x: self.attn_boundary.finish(x, forward_batch)),
                ("ffn_prepare", lambda x: self.ffn_boundary.prepare(x, forward_batch)),
                ("moe", lambda x: self.mlp(x)),
                ("ffn_finish", lambda x: self.ffn_boundary.finish(x, forward_batch)),
            ):
                step = time.perf_counter_ns()
                hidden_states = action(hidden_states)
                record["layer_ns"][key] = time.perf_counter_ns() - step
            return hidden_states
        finally:
            record["layer_ms"] = (time.perf_counter_ns() - started) / 1e6
            _CURRENT.reset(record_token)
            _ACTIVE_ATTN.reset(active_token)
            if record["operator_calls"] != 1 or record["_moe_starts"]:
                raise RuntimeError(f"Unexpected selected-layer trace: {record}")
            record.pop("_moe_starts")
            with TRACE.open("a") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    model.KimiDecoderLayer.forward = layer
    print("Three-arm KDA layer timing installed: layer=1", flush=True)
