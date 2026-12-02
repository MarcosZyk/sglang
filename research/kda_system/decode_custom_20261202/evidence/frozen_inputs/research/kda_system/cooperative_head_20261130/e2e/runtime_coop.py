"""Experimental serving route: existing AMX operator vs cooperative prefill."""
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
CONTROL = Path(os.environ["AMX_KDA_COOP_CONTROL"])
TRACE = Path(os.environ["AMX_KDA_COOP_TRACE"])


def install():
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"))
    import runtime_ab as base
    base.install()
    for rel in (
        ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
        ".cache/torch_extensions/kda_graph_coop_e2e_20261201/kda_graph_coop_e2e_20261201.so",
    ):
        torch.ops.load_library(str(ROOT / rel))
    graph = torch.ops.kda_graph_coop_e2e
    def selected():
        mode = json.loads(CONTROL.read_text())["variant"]
        if mode not in ("amx", "coop"):
            raise RuntimeError(f"Unknown cooperative KDA mode: {mode}")
        return 1 if mode == "amx" else 2
    base.variant = selected

    def forward(*args, **kwargs):
        if kwargs or len(args) != 20 or args[-2] not in (1, 2):
            raise RuntimeError("Experimental full KDA operator expects 20 positional arguments")
        result = graph.forward(*args)
        if not args[-3]:
            control = json.loads(CONTROL.read_text())
            with TRACE.open("a") as stream:
                stream.write(json.dumps({
                    "case": control.get("case"), "phase": control.get("phase"),
                    "variant": control["variant"], "core_variant": args[-2],
                    "tokens": int(args[0].size(0)),
                    "team_eligible": bool(args[-2] == 2 and args[0].size(0) > 16),
                }) + "\n")
        return result

    torch.ops.kda_graph_ab_v2.forward = forward
    torch.ops.kda_graph_ab_v2.reserve_forward_workspace = graph.reserve_forward_workspace
    print("KDA cooperative end-to-end test route installed", flush=True)
