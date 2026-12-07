"""Complete the unchanged V2 confirmation's numerical analysis without optional plotting."""
from pathlib import Path
assert Path("/.dockerenv").exists()
path=Path("/workspace/research/kda_system/gpu_naive_port_20261111/analyze_verify.py")
source=path.read_text().split("# Compact artifact suitable for later paper integration.")[0]
exec(compile(source,str(path),"exec"),{"__name__":"__main__","__file__":str(path)})
