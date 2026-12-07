from .paths import BUILD
"""Opt-in A3B BF16 MoE workspace, shared by the sequential layers of one model.

The two scratch tensors are allocated and faulted in at model construction. The
installed SGLang operator remains the A variant; the isolated C++ clone is B.
"""
import contextvars
import functools
import json
import os
from pathlib import Path
import threading
import time

import torch

LIB = BUILD / "sgl_moe_workspace_20261129/sgl_moe_workspace_20261129.so"
MAX_PREFILL_TOKENS = int(os.environ.get("AMX_MOE_WORKSPACE_MAX_TOKENS", "4096"))
CONTROL = os.environ.get("AMX_MOE_VARIANT_CONTROL")
DEFAULT_VARIANT = os.environ.get("AMX_MOE_DEFAULT_VARIANT", "candidate")
_ACTIVE = contextvars.ContextVar("active_a3b_moe_arena", default=None)
_VARIANT = contextvars.ContextVar("a3b_moe_variant", default=DEFAULT_VARIANT)
_TRACE_SINK = None
_INSTALLED = False


def required_capacity(m: int, k: int, n: int, e: int, topk: int, threads: int):
    """Exact BF16 UNQUANT sizes from the installed moe.cpp (BLOCK_M/N = 32)."""
    block_m = block_n = 32
    padded = m * topk + e * (block_m - 1)
    blocks = (padded + block_m - 1) // block_m
    ids = padded + blocks + (threads + 1) * e + (e + 1) + (blocks + 1)
    data = m * topk * (n + k) * 2
    data += threads * block_m * k * 2
    data += threads * 2 * block_m * block_n * 4
    return ids, data


class WorkspaceArena:
    def __init__(self, m: int, k: int, n: int, e: int, topk: int, threads: int):
        self.max_tokens = m
        self.max_threads = threads
        ids, data = required_capacity(m, k, n, e, topk, threads)
        self.ids = torch.empty(ids, dtype=torch.int32, device="cpu")
        self.data = torch.empty(data, dtype=torch.int8, device="cpu")
        # Fault in pages at startup, before any measured model forward.
        self.ids.zero_()
        self.data.zero_()
        self.ids_ptr = self.ids.data_ptr()
        self.data_ptr = self.data.data_ptr()
        self.reserve_count = 1
        self.candidate_calls = 0
        self.forward_calls = 0
        self.lock = threading.Lock()

    def check(self, m: int, k: int, n: int, e: int, topk: int):
        if m > self.max_tokens or torch.get_num_threads() > self.max_threads:
            raise RuntimeError("MoE shape or thread count exceeds startup workspace capacity")
        ids, data = required_capacity(m, k, n, e, topk, torch.get_num_threads())
        if ids > self.ids.numel() or data > self.data.numel():
            raise RuntimeError(
                f"MoE workspace capacity exceeded: ids={ids}/{self.ids.numel()}, "
                f"data={data}/{self.data.numel()}"
            )
        if self.ids.data_ptr() != self.ids_ptr or self.data.data_ptr() != self.data_ptr:
            raise RuntimeError("MoE workspace address changed after startup")


def _selected_variant():
    if CONTROL:
        return json.loads(Path(CONTROL).read_text())["variant"]
    return DEFAULT_VARIANT


def install(trace_sink=None):
    global _TRACE_SINK, _INSTALLED
    if _INSTALLED:
        raise RuntimeError("MoE workspace hook already installed")
    if MAX_PREFILL_TOKENS < 1:
        raise ValueError("AMX_MOE_WORKSPACE_MAX_TOKENS must be positive")
    if not Path("/.dockerenv").exists() or not LIB.is_file():
        raise RuntimeError(f"MoE workspace binary is unavailable in Docker: {LIB}")
    _TRACE_SINK = trace_sink
    torch.ops.load_library(str(LIB))
    from sglang.srt.models import kimi_linear as model

    original_init = model.KimiLinearForCausalLM.__init__

    @functools.wraps(original_init)
    def init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        if config.is_moe and config.n_routed_experts:
            self._amx_moe_workspace = WorkspaceArena(
                MAX_PREFILL_TOKENS,
                int(config.hidden_size),
                int(config.moe_intermediate_size),
                int(config.n_routed_experts),
                int(config.num_experts_per_token),
                torch.get_num_threads(),
            )

    model.KimiLinearForCausalLM.__init__ = init
    original_forward = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_forward)
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        arena = getattr(self, "_amx_moe_workspace", None)
        variant = _selected_variant()
        if variant not in ("A1", "A2", "baseline", "B", "candidate"):
            raise ValueError(f"Unknown MoE workspace variant: {variant}")
        # One model runner executes the layers sequentially. Detect an unexpected
        # overlapping forward rather than sharing mutable scratch concurrently.
        if arena is not None and not arena.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent model forwards cannot share this MoE workspace")
        active = _ACTIVE.set(arena)
        chosen = variant  # Public workspace repair is identical for EXTEND and DECODE.
        selected = _VARIANT.set(chosen)
        try:
            if arena is not None:
                arena.forward_calls += 1
            return original_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            _VARIANT.reset(selected)
            _ACTIVE.reset(active)
            if arena is not None:
                arena.lock.release()

    model.KimiLinearForCausalLM.forward = forward
    original_op = torch.ops.sgl_kernel.fused_experts_cpu

    def fused_experts(*args, **kwargs):
        variant = _VARIANT.get()
        arena = _ACTIVE.get()
        record = _TRACE_SINK() if _TRACE_SINK else None
        start = time.perf_counter_ns() if record is not None else 0
        if variant in ("A1", "A2", "baseline"):
            result = original_op(*args, **kwargs)
        else:
            if kwargs or len(args) != 18 or arena is None:
                raise RuntimeError("A3B BF16 MoE expects 18 positional args and an active model")
            x, w1, w2, topk_weights = args[:4]
            if x.dtype != torch.bfloat16 or int(args[6]) != 0 or not args[16]:
                raise RuntimeError("Reusable MoE supports only packed BF16 UNQUANT")
            if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3 or topk_weights.ndim != 2:
                raise RuntimeError("Unexpected MoE tensor ranks")
            m, k = x.shape
            e, twice_n, packed_k = w1.shape
            n = twice_n // 2
            if twice_n % 2 or packed_k != k or list(w2.shape) != [e, k, n]:
                raise RuntimeError("Unexpected packed MoE weight geometry")
            arena.check(m, k, n, e, topk_weights.shape[1])
            result = torch.ops.sgl_moe_workspace.fused_experts_cpu(
                *args, arena.ids, arena.data
            )
            arena.candidate_calls += 1
        if record is not None:
            record["moe_workspace"] = {
                "variant": variant,
                "op_wall_ms": (time.perf_counter_ns() - start) / 1e6,
                "ids_bytes": None if arena is None else arena.ids.numel() * 4,
                "data_bytes": None if arena is None else arena.data.numel(),
                "reserve_count": None if arena is None else arena.reserve_count,
                "candidate_calls": None if arena is None else arena.candidate_calls,
                "forward_calls": None if arena is None else arena.forward_calls,
                "ids_ptr": None if arena is None else arena.ids_ptr,
                "data_ptr": None if arena is None else arena.data_ptr,
            }
        return result

    torch.ops.sgl_kernel.fused_experts_cpu = fused_experts
    _INSTALLED = True
    print(
        f"A3B MoE workspace installed: max_tokens={MAX_PREFILL_TOKENS}, "
        "allocation=model construction", flush=True
    )
