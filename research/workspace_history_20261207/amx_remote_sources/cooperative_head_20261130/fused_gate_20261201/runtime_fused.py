"""Isolated full-operator serving route: team W8 vs fused gate+team W8."""
import contextvars
import functools
import json
import os
from pathlib import Path
import time

import torch

ROOT=Path("/workspace")
CONTROL=Path(os.environ["AMX_FUSED_GATE_CONTROL"])
TRACE=Path(os.environ["AMX_FUSED_GATE_ROUTE_TRACE"])
ACTIVE=contextvars.ContextVar("fused_gate_active",default=None)
SAMPLES=contextvars.ContextVar("fused_gate_samples",default=None)

def install():
    for rel in (
        ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so",
        ".cache/torch_extensions/kda_graph_fused_e2e_20261201/kda_graph_fused_e2e_20261201.so",
    ):
        torch.ops.load_library(str(ROOT/rel))
    graph=torch.ops.kda_graph_fused_e2e
    from sglang.srt.models import kimi_linear as model
    old_outer=model.KimiLinearForCausalLM.forward
    @functools.wraps(old_outer)
    def outer(self,input_ids,positions,forward_batch,*args,**kwargs):
        control=json.loads(CONTROL.read_text())
        assert control["variant"] in ("team_a","team_b","fused")
        token=ACTIVE.set(control)
        try:
            return old_outer(self,input_ids,positions,forward_batch,*args,**kwargs)
        finally:
            ACTIVE.reset(token)
    model.KimiLinearForCausalLM.forward=outer

    old_layer=model.KimiDecoderLayer.forward
    @functools.wraps(old_layer)
    def layer(self,positions,hidden_states,forward_batch,zero_allocator):
        if getattr(self.self_attn,"layer_idx",-1)!=1:
            return old_layer(self,positions,hidden_states,forward_batch,zero_allocator)
        samples=[]
        token=SAMPLES.set(samples)
        start=time.perf_counter_ns()
        try:
            result=old_layer(self,positions,hidden_states,forward_batch,zero_allocator)
            elapsed=(time.perf_counter_ns()-start)/1e6
        finally:
            SAMPLES.reset(token)
        assert len(samples)==1,(forward_batch.forward_mode.name,samples)
        control=ACTIVE.get()
        row={
            "case":control.get("case"),"variant":control["variant"],
            "phase":control.get("phase"),
            "mode":forward_batch.forward_mode.name,
            "tokens":int(positions.numel()),
            "layer_idx":1,"layer_ms":elapsed,
            "operator_ms":samples[0]["operator_ms"],
            "operator_tokens":samples[0]["tokens"],
            "core_variant":samples[0]["core_variant"],
        }
        with TRACE.open("a") as stream:
            stream.write(json.dumps(row)+"\n")
        return result
    model.KimiDecoderLayer.forward=layer

    def forward(*args,**kwargs):
        if kwargs or len(args)!=20 or args[-2]!=1:
            raise RuntimeError("Fused full graph expects 20 positional AMX ABI arguments")
        control=ACTIVE.get()
        if control is None:
            raise RuntimeError("Missing fused gate control")
        arm=3 if control["variant"]=="fused" else 2
        start=time.perf_counter_ns()
        result=graph.forward(*args[:-2],arm,args[-1])
        elapsed=(time.perf_counter_ns()-start)/1e6
        samples=SAMPLES.get()
        if samples is not None:
            samples.append({"operator_ms":elapsed,"tokens":int(args[0].size(0)),
                            "core_variant":arm})
        return result
    torch.ops.kda_graph_ab_v2.forward=forward
    torch.ops.kda_graph_ab_v2.reserve_forward_workspace=graph.reserve_forward_workspace
    print("Isolated fused-gate full KDA serving route installed",flush=True)
