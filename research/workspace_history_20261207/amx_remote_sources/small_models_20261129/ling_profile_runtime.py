"""SGLang Ling 3.0 tiny FP8 CPU KDA layer-1 phase probe."""
import contextvars
import functools
import json
import os
from pathlib import Path
import time

import torch

ROOT = Path("/workspace")
TRACE = Path(os.environ["AMX_LING_LAYER_TRACE"])
TARGET_LAYER = int(os.environ.get("AMX_LING_LAYER_ID", "1"))
TARGET_TOKENS = int(os.environ.get("AMX_LING_TOKENS", "1024"))
DIAG = os.environ.get("AMX_LING_DIAG") == "1"
_ACTIVE = contextvars.ContextVar("ling_kda_layer_probe", default=None)
_DIAG_SNAPSHOTS = []
_REBOUND = False


def _thread_snapshot(label):
    import collections
    widths = collections.Counter()
    pins = collections.Counter()
    pin_examples = collections.defaultdict(list)
    for task in Path("/proc/self/task").iterdir():
        tid = int(task.name)
        affinity = os.sched_getaffinity(tid)
        widths[len(affinity)] += 1
        if len(affinity) == 1:
            cpu = next(iter(affinity))
            pins[cpu] += 1
            if len(pin_examples[cpu]) < 5:
                pin_examples[cpu].append([tid, (task / "comm").read_text().strip()])
    return {
        "label": label, "pid": os.getpid(), "torch_threads": torch.get_num_threads(),
        "main_affinity": sorted(os.sched_getaffinity(0)),
        "thread_affinity_widths": dict(widths),
        "unique_pinned_cpus": len(pins),
        "top_pinned_cpus": pins.most_common(5),
        "top_pin_examples": {str(cpu): pin_examples[cpu] for cpu, _ in pins.most_common(5)},
    }


def install():
    import sys
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"))
    import unified_runtime_baseline as baseline
    baseline.PROFILE = True
    baseline.install()

    from sglang.srt.models import bailing_moe_v3 as model
    from sglang.srt.models.kimi_linear import KimiDeltaAttention

    # The baseline adapter patches KimiDeltaAttention.forward, inherited by
    # BailingKDA. Reserve its operator scratch at this model's forward boundary.
    original_outer = model.BailingMoeV3ForCausalLM.forward

    @functools.wraps(original_outer)
    def outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        global _REBOUND
        target_prefill = (forward_batch.forward_mode.is_extend()
                          and int(positions.numel()) == TARGET_TOKENS)
        if DIAG and target_prefill:
            _DIAG_SNAPSHOTS.clear()
            _DIAG_SNAPSHOTS.append(_thread_snapshot("outer_entry"))
        if forward_batch.forward_mode.is_extend():
            heads = max(
                (
                    layer.attention.local_num_heads
                    for layer in self.model.layers
                    if isinstance(getattr(layer, "attention", None), KimiDeltaAttention)
                ),
                default=0,
            )
            if heads:
                torch.ops.kda_gpu_graph_baseline.reserve_forward_workspace(
                    positions, int(positions.numel()), int(heads)
                )
        if DIAG and target_prefill:
            _DIAG_SNAPSHOTS.append(_thread_snapshot("outer_after_reserve"))
        if target_prefill and os.environ.get("AMX_LING_REBIND") == "1" and not _REBOUND:
            torch.ops.sgl_kernel.init_cpu_threads_env(
                os.environ["SGLANG_CPU_OMP_THREADS_BIND"]
            )
            _REBOUND = True
            if DIAG:
                _DIAG_SNAPSHOTS.append(_thread_snapshot("outer_after_rebind"))
        return original_outer(self, input_ids, positions, forward_batch, *args, **kwargs)

    model.BailingMoeV3ForCausalLM.forward = outer

    original_op = torch.ops.kda_gpu_graph_baseline.forward

    def timed_op(*args, **kwargs):
        record = _ACTIVE.get()
        if DIAG and record is not None:
            record["operator_inputs"] = [
                {"shape": list(x.shape), "dtype": str(x.dtype), "stride": list(x.stride())}
                if isinstance(x, torch.Tensor) else None for x in args[:12]
            ]
        started = time.perf_counter_ns()
        out, phases = original_op(*args, **kwargs)
        if record is not None:
            record["operator_ms"] = (time.perf_counter_ns() - started) / 1e6
            record["operator_phases_ms"] = None if phases is None else phases.tolist()
            record["operator_calls"] += 1
        return out, phases

    torch.ops.kda_gpu_graph_baseline.forward = timed_op

    original_layer = model.BailingMoELinearDecoderLayer.forward

    @functools.wraps(original_layer)
    def layer_forward(self, hidden_states, positions, forward_batch, zero_allocator, *args, **kwargs):
        selected = (
            self.layer_id == TARGET_LAYER
            and forward_batch.forward_mode.is_extend()
            and int(hidden_states.shape[0]) == TARGET_TOKENS
        )
        if not selected:
            first_layer = (DIAG and self.layer_id == 0
                           and forward_batch.forward_mode.is_extend()
                           and int(hidden_states.shape[0]) == TARGET_TOKENS)
            if first_layer:
                _DIAG_SNAPSHOTS.append(_thread_snapshot("layer0_entry"))
            out = original_layer(
                self, hidden_states, positions, forward_batch, zero_allocator,
                *args, **kwargs
            )
            if first_layer:
                _DIAG_SNAPSHOTS.append(_thread_snapshot("layer0_exit"))
            return out
        record = {
            "layer_id": self.layer_id, "mode": forward_batch.forward_mode.name,
            "tokens": int(hidden_states.shape[0]), "hidden_dim": int(hidden_states.shape[1]),
            "attention_type": int(self.attention_type), "is_sparse": bool(self.is_layer_sparse),
            "operator_calls": 0, "stage_ns": {},
            "mlp_class": type(self.mlp).__name__,
        }
        if DIAG:
            experts = getattr(self.mlp, "experts", None)
            record["diag"] = {
                "snapshots": list(_DIAG_SNAPSHOTS) + [_thread_snapshot("layer1_entry")],
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "main_affinity": sorted(os.sched_getaffinity(0)),
                "experts_quant_method": type(getattr(experts, "quant_method", None)).__name__,
                "expert_w13_dtype": str(getattr(experts, "w13_weight", torch.empty(0)).dtype),
                "expert_w2_dtype": str(getattr(experts, "w2_weight", torch.empty(0)).dtype),
            }
        targets = [
            (self.attn_boundary, "prepare", "attention_prepare"),
            (self.input_layernorm, "forward", "input_norm"),
            (self.attention, "forward", "attention"),
            (self.attention, "forward_qkvbfg", "input_projection_unfused"),
            (self.attention, "forward_qkvbfg_fused", "input_projection_fused"),
            (self.attention.o_proj, "forward", "output_projection"),
            (self.attn_boundary, "finish", "attention_finish"),
            (self.ffn_boundary, "prepare", "ffn_prepare"),
            (self.post_attention_layernorm, "forward", "post_norm"),
            (self.mlp, "forward", "mlp"),
            (self.ffn_boundary, "finish", "ffn_finish"),
        ]
        if isinstance(self.mlp, model.BailingMoE):
            targets.extend([
                (self.mlp, "_forward_shared_experts", "shared_experts"),
                (self.mlp, "_forward_gate", "router_projection"),
                (self.mlp.topk, "forward", "routing_topk"),
                (self.mlp.experts, "forward", "routed_experts"),
            ])
        else:
            for attr, label in (
                ("gate_up_proj", "mlp_gate_up"),
                ("act_fn", "mlp_activation"),
                ("down_proj", "mlp_down"),
            ):
                component = getattr(self.mlp, attr, None)
                if component is not None:
                    targets.append((component, "forward", label))
        patches = []
        for obj, attr, label in targets:
            original = getattr(obj, attr)
            record["stage_ns"][label] = 0

            def timed(*call_args, _original=original, _label=label, **call_kwargs):
                start = time.perf_counter_ns()
                try:
                    return _original(*call_args, **call_kwargs)
                finally:
                    record["stage_ns"][_label] += time.perf_counter_ns() - start

            setattr(obj, attr, timed)
            patches.append((obj, attr, original))
        token = _ACTIVE.set(record)
        started = time.perf_counter_ns()
        try:
            output = original_layer(
                self, hidden_states, positions, forward_batch, zero_allocator,
                *args, **kwargs
            )
        finally:
            record["layer_ms"] = (time.perf_counter_ns() - started) / 1e6
            _ACTIVE.reset(token)
            for obj, attr, original in reversed(patches):
                setattr(obj, attr, original)
        record["stage_ms"] = {k: v / 1e6 for k, v in record.pop("stage_ns").items()}
        record["output_shape"] = list(output.shape)
        record["output_dtype"] = str(output.dtype)
        if DIAG:
            record["diag"]["snapshots"].append(_thread_snapshot("layer1_exit"))
            import collections
            task_root = Path("/proc/self/task")
            record["diag"]["thread_affinity_widths"] = dict(collections.Counter(
                len(os.sched_getaffinity(int(task.name))) for task in task_root.iterdir()
            ))
            elementwise = torch.full(
                (TARGET_TOKENS, self.attention.local_num_heads, 128), 0.1,
                dtype=torch.float32,
            )
            elementwise_ms = []
            for _ in range(4):
                t0 = time.perf_counter_ns()
                elementwise.sigmoid_()
                elementwise_ms.append((time.perf_counter_ns() - t0) / 1e6)
            record["diag"]["fp32_sigmoid_ms"] = elementwise_ms
        with TRACE.open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        if record["operator_calls"] != 1 or record["operator_phases_ms"] is None:
            raise RuntimeError(f"Ling KDA operator dispatch missing: {record}")
        return output

    model.BailingMoELinearDecoderLayer.forward = layer_forward
    print("Ling FP8 CPU KDA layer probe installed", TARGET_LAYER, flush=True)
