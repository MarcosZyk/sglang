"""Prepare a one-KDA-layer SGLang CPU model from the pinned K3 small config."""
import json
from pathlib import Path

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "models/Kimi-K3-4.6B-A4.5B-small"
DEST = ROOT / "research/kda_system/small_models_20261129/k3_layer0_model"
DEST.mkdir(parents=True, exist_ok=True)
upstream = json.loads((SOURCE / "config.json").read_text())
config = dict(upstream["text_config"])
assert config["num_hidden_layers"] == 2
assert config["linear_attn_config"]["kda_layers"] == [1]
assert config["linear_attn_config"]["full_attn_layers"] == [2]
config["architectures"] = ["KimiK3LinearForCausalLM"]
config["model_type"] = "kimi_linear"
config["num_hidden_layers"] = 1
config["linear_attn_config"] = dict(config["linear_attn_config"])
config["linear_attn_config"]["full_attn_layers"] = []
config.pop("quantization_config", None)
config.pop("auto_map", None)
(DEST / "config.json").write_text(json.dumps(config, indent=2) + "\n")
for source in SOURCE.iterdir():
    if source.name in {
        "config.json", "model.safetensors", "model.safetensors.partial",
        "source.json", "metadata_receipt.json", ".cache",
    } or source.is_dir():
        continue
    target = DEST / source.name
    if target.is_symlink() and target.resolve() == source.resolve():
        continue
    if target.exists() or target.is_symlink():
        raise RuntimeError(f"Unexpected existing file: {target}")
    target.symlink_to(source)
for name in ("special_tokens_map.json", "chat_template.jinja"):
    target = DEST / name
    source = ROOT / "models/Kimi-Linear-48B-A3B-Instruct" / name
    if source.exists() and not target.exists():
        target.symlink_to(source)
print(json.dumps({
    "model_dir": str(DEST), "source_repo": "inference-optimization/Kimi-K3-4.6B-A4.5B-small",
    "source_revision": json.loads((SOURCE / "metadata_receipt.json").read_text())["revision"],
    "layers": config["num_hidden_layers"], "attention": config["linear_attn_config"],
    "hidden_size": config["hidden_size"],
}), flush=True)
