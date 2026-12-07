"""Shared decode caches, common routing overhead, opt-in capped native arm."""
from pathlib import Path
import runpy
ROOT=Path("/workspace");HERE=ROOT/"research/kda_system/priority_checks_20261207"
runpy.run_path(str(HERE.parent/"paper_clean_20261207/plugin/sitecustomize.py"))
import torch,decode_route,runtime_clean
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_decode_capped_20261207/kda_decode_capped_20261207.so"))
original=decode_route.OP
class CommonNativeRoute:
 pack=staticmethod(original.pack)
 @staticmethod
 def forward(*args):
  fn=torch.ops.kda_decode_capped_20261207.forward if runtime_clean.control()["variant"]=="Capped" else original.forward
  return fn(*args)
decode_route.CONFIGS["Capped"]=(2,0,1)
decode_route.OP=CommonNativeRoute
print("PRIORITY_CAPPED_DECODE_READY",flush=True)
