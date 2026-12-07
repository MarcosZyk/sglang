"""Prepare a one-layer text-only K3 model for SGLang CPU path checks."""
import json
from pathlib import Path

ROOT = Path("/workspace")
SOURCE = ROOT / "reports/kda_system/assets/config.json"
DEST = ROOT / "research/kda_system/k3_sglang_layer_20261128/model"
TOKENIZER = ROOT / "models/Kimi-Linear-48B-A3B-Instruct"
DEST.mkdir(parents=True, exist_ok=True)
original = json.loads(SOURCE.read_text())["text_config"]
config = dict(original)
config["architectures"] = ["KimiK3LinearForCausalLM"]
config["model_type"] = "kimi_linear"
config["num_hidden_layers"] = 1
config["linear_attn_config"] = dict(original["linear_attn_config"])
config["linear_attn_config"]["kda_layers"] = [1]
config["linear_attn_config"]["full_attn_layers"] = []
config.pop("quantization_config", None)  # The selected dense layer is BF16.
config.pop("auto_map", None)
(DEST / "config.json").write_text(json.dumps(config, indent=2) + "\n")
for name in ("tokenizer_config.json", "special_tokens_map.json",
             "tokenization_kimi.py", "tiktoken.model",
             "chat_template.jinja", "generation_config.json"):
    link = DEST / name
    if not link.exists():
        link.symlink_to(TOKENIZER / name)
print(json.dumps({"model_dir": str(DEST), "layers": config["num_hidden_layers"],
                  "arch": config["architectures"], "hidden_act": config["hidden_act"],
                  "attn_res_block_size": config["attn_res_block_size"]}))
