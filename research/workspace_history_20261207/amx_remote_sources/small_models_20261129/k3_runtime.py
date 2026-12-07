"""Run SGLang's K3 layer flow with CPU ports for GPU-only internals."""
import functools
import json
import os
from pathlib import Path
import time

import torch

ROOT = Path("/workspace")
TRACE = Path(os.environ["AMX_K3_LAYER_TRACE"])


def install():
    import sys
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"))
    import unified_runtime_baseline as baseline
    baseline.load()
    sys.path.insert(0, str(ROOT / "research/kda_system/short_conv_support_20261127/unified_operator_20261128"))
    import fp32_conv
    fp32_conv.install()

    from sglang.srt.models import kimi_k3 as model
    from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
    from sglang.srt.utils import use_intel_amx_backend

    original_backend_init = IntelAMXAttnBackend.__init__
    @functools.wraps(original_backend_init)
    def pure_kda_backend_init(self, runner):
        # The truncated model has no full-attention layers. SGLang still
        # constructs the unused full-attention backend, whose constructor
        # assumes at least one KV buffer. Give only that constructor a dummy
        # buffer; the real KDA cache and forward path are unchanged.
        pool = runner.token_to_kv_pool
        mapping = getattr(pool, "full_attention_layer_id_mapping", None)
        if mapping is None or len(mapping):
            return original_backend_init(self, runner)
        get_value_buffer = pool.get_value_buffer
        pool.full_attention_layer_id_mapping = {0: 0}
        pool.get_value_buffer = lambda unused_layer: torch.empty((1, 1, 1), dtype=torch.bfloat16)
        try:
            return original_backend_init(self, runner)
        finally:
            pool.full_attention_layer_id_mapping = mapping
            pool.get_value_buffer = get_value_buffer
    IntelAMXAttnBackend.__init__ = pure_kda_backend_init

    from sglang.srt.layers import attn_residual
    original_mix = attn_residual._mix_fused
    @functools.wraps(original_mix)
    def cpu_mix(prefix_sum, bank, nvb, score_proj, score_norm):
        if prefix_sum.device.type == "cpu":
            return attn_residual.aggregate_stream_torch(
                prefix_sum, bank, nvb, score_proj, score_norm
            )
        return original_mix(prefix_sum, bank, nvb, score_proj, score_norm)
    attn_residual._mix_fused = cpu_mix

    if os.environ.get("AMX_K3_LOAD_REAL_LAYER") == "1":
        from safetensors import safe_open
        from sglang.srt.model_loader import loader
        original_dummy_init = loader.initialize_dummy_weights
        selected_files = [
            ROOT / "models/Kimi-K3-4.6B-A4.5B-small/model.safetensors",
        ]

        @functools.wraps(original_dummy_init)
        def initialize_with_trained_layer(model_instance, *args, **kwargs):
            result = original_dummy_init(model_instance, *args, **kwargs)
            if isinstance(model_instance, model.KimiK3LinearForCausalLM):
                source_keys = []
                def selected_weights():
                    for path in selected_files:
                        with safe_open(path, framework="pt", device="cpu") as source:
                            for key in source.keys():
                                if not (
                                    key.startswith("language_model.model.layers.0.")
                                    or key == "language_model.model.embed_tokens.weight"
                                ):
                                    continue
                                source_keys.append(key)
                                yield key.removeprefix("language_model."), source.get_tensor(key)
                loaded = model_instance.load_weights(selected_weights())
                required = {
                    "model.layers.0.self_attn.fused_qkvg_proj.weight",
                    "model.layers.0.self_attn.qkv_conv1d.weight",
                    "model.layers.0.mlp.gate_up_proj.weight",
                    "model.layers.0.mlp.down_proj.weight",
                }
                assert required.issubset(loaded), sorted(required - loaded)
                assert len(source_keys) in (23, 24) and len(loaded) >= 17, (len(source_keys), len(loaded))
                print("K3_SMALL_LAYER_WEIGHTS", len(source_keys), len(loaded), flush=True)
            return result
        loader.initialize_dummy_weights = initialize_with_trained_layer

    original_model_init = model.KimiK3LinearModel.__init__
    @functools.wraps(original_model_init)
    def cpu_model_init(self, *args, **kwargs):
        # Installed SGLang 0.5.22 unconditionally builds CUDA side streams.
        original_stream = torch.cuda.Stream
        torch.cuda.Stream = lambda *unused_args, **unused_kwargs: None
        try:
            return original_model_init(self, *args, **kwargs)
        finally:
            torch.cuda.Stream = original_stream
    model.KimiK3LinearModel.__init__ = cpu_model_init

    original_attention = model.KimiK3DeltaAttention.forward
    @functools.wraps(original_attention)
    def cpu_attention(self, hidden_states, positions, forward_batch, zero_allocator):
        if self.layer_idx != 0:
            return original_attention(self, hidden_states, positions, forward_batch, zero_allocator)
        if not (forward_batch.forward_mode.is_extend() or forward_batch.forward_mode.is_decode()):
            return original_attention(self, hidden_states, positions, forward_batch, zero_allocator)
        assert self.use_full_rank_gate and not self.all_reduce_fusion
        started = time.perf_counter_ns()
        mixed, beta, forget, norm_gate = self.forward_qkvbfg_fused(hidden_states)
        projection_ms = (time.perf_counter_ns() - started) / 1e6
        self.lower_bound = self.attn.lower_bound
        args = baseline._arguments(self, forward_batch, mixed, beta, forget, norm_gate)
        capture_attention = (
            os.environ.get("AMX_K3_CAPTURE_LAYER") == "1"
            and forward_batch.forward_mode.is_extend()
            and mixed.shape[0] == int(os.environ.get("AMX_K3_TOKENS", "8"))
        )
        if capture_attention:
            selected = args[12].to(torch.long)
            conv_before = args[10].index_select(0, selected).clone()
            core_before = args[11].index_select(0, selected).clone()
        started = time.perf_counter_ns()
        out, phases = torch.ops.kda_gpu_graph_baseline.forward(*args, True)
        operator_ms = (time.perf_counter_ns() - started) / 1e6
        started = time.perf_counter_ns()
        projected, _ = self.o_proj(out)
        output_projection_ms = (time.perf_counter_ns() - started) / 1e6
        if capture_attention:
            torch.save({
                "attention_input": hidden_states.detach().clone(),
                "mixed": mixed.detach().clone(),
                "beta": beta.detach().clone(),
                "forget": forget.detach().clone(),
                "norm_gate": norm_gate.detach().clone(),
                "operator_output": out.detach().clone(),
                "projected": projected.detach().clone(),
                "conv_before": conv_before,
                "core_before": core_before,
                "indices": args[12].detach().clone(),
                "cu": args[13].detach().clone(),
                "prefix": args[14].detach().clone(),
            }, TRACE.parent / "attention_io.pt")
        self._amx_k3_probe = {
            "attention_projection_ms": projection_ms,
            "operator_ms": operator_ms,
            "operator_phases_ms": phases.tolist(),
            "output_projection_ms": output_projection_ms,
            "mode": forward_batch.forward_mode.name,
            "mixed_shape": list(mixed.shape),
            "core_shape": list(out.shape),
            "qkvg_amx": use_intel_amx_backend(self.fused_qkvg_proj),
            "output_proj_amx": use_intel_amx_backend(self.o_proj),
        }
        return projected
    model.KimiK3DeltaAttention.forward = cpu_attention

    original_layer = model.KimiK3DecoderLayer.forward
    @functools.wraps(original_layer)
    def cpu_layer(self, *args, **kwargs):
        forward_batch = args[2] if len(args) > 2 else kwargs["forward_batch"]
        hidden_states = args[1] if len(args) > 1 else kwargs["hidden_states"]
        capture = (
            self.layer_idx == 0
            and os.environ.get("AMX_K3_CAPTURE_LAYER") == "1"
            and forward_batch.forward_mode.is_extend()
            and hidden_states.shape[0] == int(os.environ.get("AMX_K3_TOKENS", "8"))
        )
        input_snapshot = hidden_states.detach().clone() if capture else None
        snapshots = {}
        hooks = []
        if capture:
            def save_output(name):
                return lambda unused_module, unused_inputs, value: snapshots.__setitem__(
                    name, value.detach().clone()
                )
            def save_input(name):
                return lambda unused_module, values: snapshots.__setitem__(
                    name, values[0].detach().clone()
                )
            hooks.append(self.input_layernorm.register_forward_hook(save_output("attention_input")))
            hooks.append(self.self_attn.register_forward_hook(save_output("attention_output")))
            hooks.append(self.mlp.register_forward_pre_hook(save_input("mlp_input")))
            hooks.append(self.mlp.register_forward_hook(save_output("mlp_output")))
        stage_profile = (
            self.layer_idx == 0
            and os.environ.get("AMX_K3_STAGE_PROFILE") == "1"
            and forward_batch.forward_mode.is_extend()
        )
        stage_ns = {}
        timed_methods = []
        if stage_profile:
            targets = (
                (self.attn_boundary, "prepare", "attention_prepare"),
                (self.input_layernorm, "forward", "input_norm"),
                (self.self_attn, "forward", "attention"),
                (self.attn_boundary, "finish", "attention_finish"),
                (self.ffn_boundary, "prepare", "ffn_prepare"),
                (self.post_attention_layernorm, "forward", "post_norm"),
                (self.mlp, "forward", "mlp"),
                (self.mlp.gate_up_proj, "forward", "mlp_gate_up"),
                (self.mlp.act_fn, "forward", "mlp_activation"),
                (self.mlp.down_proj, "forward", "mlp_down"),
                (self.ffn_boundary, "finish", "ffn_finish"),
            )
            for target, attribute, name in targets:
                original_method = getattr(target, attribute)
                stage_ns[name] = 0
                def timed(*call_args, _original=original_method, _name=name, **call_kwargs):
                    tick = time.perf_counter_ns()
                    try:
                        return _original(*call_args, **call_kwargs)
                    finally:
                        stage_ns[_name] += time.perf_counter_ns() - tick
                setattr(target, attribute, timed)
                timed_methods.append((target, attribute, original_method))
        started = time.perf_counter_ns()
        profile_ops = (
            self.layer_idx == 0
            and os.environ.get("AMX_K3_PROFILE_OPS") == "1"
            and forward_batch.forward_mode.is_extend()
        )
        try:
            if profile_ops:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                    output = original_layer(self, *args, **kwargs)
            else:
                output = original_layer(self, *args, **kwargs)
        finally:
            for target, attribute, original_method in reversed(timed_methods):
                setattr(target, attribute, original_method)
            for hook in hooks:
                hook.remove()
        if self.layer_idx == 0:
            record = {
                "layer_id": self.layer_idx,
                "layer_class": type(self).__name__,
                "layer_ms": (time.perf_counter_ns() - started) / 1e6,
                "attention": self.self_attn._amx_k3_probe,
                "mlp_class": type(self.mlp).__name__,
                "mlp_gate_up_amx": use_intel_amx_backend(self.mlp.gate_up_proj),
                "mlp_down_amx": use_intel_amx_backend(self.mlp.down_proj),
                "activation": type(self.mlp.act_fn).__name__,
                "attn_residuals": self.use_attn_residuals,
                "output_shape": list(output.shape),
                "gate_up_method": type(self.mlp.gate_up_proj.quant_method).__name__,
                "down_method": type(self.mlp.down_proj.quant_method).__name__,
            }
            if stage_profile:
                record["stage_ms"] = {name: duration / 1e6 for name, duration in stage_ns.items()}
            if profile_ops:
                record["custom_op_events"] = {
                    event.key: event.count
                    for event in profiler.key_averages()
                    if "sgl_kernel::" in event.key or "kda_gpu_graph_baseline::" in event.key
                }
            with TRACE.open("a") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            if capture:
                torch.save({"input": input_snapshot, "output": output.detach().clone(),
                            "positions": args[0] if args else kwargs["positions"],
                            **snapshots},
                           TRACE.parent / "layer_io.pt")
        return output
    model.KimiK3DecoderLayer.forward = cpu_layer

    original_outer = model.KimiK3LinearForCausalLM.forward
    @functools.wraps(original_outer)
    def cpu_outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        if forward_batch.forward_mode.is_extend():
            heads = self.model.layers[0].self_attn.local_num_heads
            torch.ops.kda_gpu_graph_baseline.reserve_forward_workspace(
                positions, int(positions.numel()), int(heads)
            )
        return original_outer(self, input_ids, positions, forward_batch, *args, **kwargs)
    model.KimiK3LinearForCausalLM.forward = cpu_outer
    print("K3 SGLang CPU layer probe installed", flush=True)
