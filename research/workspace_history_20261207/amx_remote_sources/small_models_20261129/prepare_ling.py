"""Prepare the real-weight four-layer Ling group containing KDA+MoE layer 1."""
from pathlib import Path
import json

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "models/Ling-3.0-tiny-fp8"
DEST = ROOT / "research/kda_system/small_models_20261129/ling_layer1_model"
receipt = json.loads((SOURCE / "source.json").read_text())
assert receipt["complete"] and receipt["repo"] == "inclusionAI/Ling-3.0-tiny-fp8"
upstream = json.loads((SOURCE / "config.json").read_text())
assert upstream["num_hidden_layers"] == 24
assert upstream["first_k_dense_replace"] == 1
assert upstream["quantization_config"]["quant_method"] == "fp8"
config = dict(upstream)
assert upstream["layer_group_size"] == 4
config["num_hidden_layers"] = 4
DEST.mkdir(parents=True, exist_ok=True)
(DEST / "config.json").write_text(json.dumps(config, indent=2) + "\n")
for source in SOURCE.iterdir():
    if source.name in {"config.json", "source.json", "weights_receipt.json", ".cache"}:
        continue
    if source.is_dir():
        continue
    target = DEST / source.name
    if target.is_symlink() and target.resolve() == source.resolve():
        continue
    if target.exists() or target.is_symlink():
        raise RuntimeError(f"Unexpected existing file: {target}")
    target.symlink_to(source)
print(json.dumps({
    "model_dir": str(DEST),
    "source_repo": receipt["repo"],
    "source_revision": receipt["revision"],
    "layers": config["num_hidden_layers"],
    "target_layer": 1,
    "quantization": config["quantization_config"]["quant_method"],
}), flush=True)
