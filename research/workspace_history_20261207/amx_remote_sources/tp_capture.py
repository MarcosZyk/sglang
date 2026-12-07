"""Capture the trained output gate for the existing image traces, in Docker.

Existing benchmark traces and original results are read-only inputs. No complete
model or scheduler is executed. The full pinned vision/projector is evaluated
again to validate the captured layer-0 inputs against the published trace.
"""
from pathlib import Path
import os
os.sched_setaffinity(0, range(32, 48))
os.environ['OMP_NUM_THREADS'] = '16'
import hashlib
import json
import sys
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
assert Path('/.dockerenv').exists()
torch.set_num_threads(16)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
root = Path('/workspace')
r = root / 'reports/kda_system'
assets = r / 'assets'
dest = root / '.cache/kda_trained'
out = r / 'tp'
out.mkdir(exist_ok=True)
trace_dest = dest / 'tp_traces'
trace_dest.mkdir(exist_ok=True)
sys.path.insert(0, str(assets.parent))
from assets.kimi_k3_vision_processing import KimiK3VisionProcessor
from assets.configuration_kimi_k3 import KimiK3VisionConfig
from assets import vision_cpu_reference as vision
config = json.loads((assets / 'config.json').read_text())
cfg = KimiK3VisionConfig(**config['vision_config'])
cfg._attn_implementation = 'eager'

def cpu_attention(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None, **kwargs):
    values = []
    for lo, hi in zip(q_cu_seqlens[:-1].tolist(), q_cu_seqlens[1:].tolist()):
        values.append(F.scaled_dot_product_attention(
            q[lo:hi].transpose(0, 1).unsqueeze(0),
            k[lo:hi].transpose(0, 1).unsqueeze(0),
            v[lo:hi].transpose(0, 1).unsqueeze(0),
            dropout_p=0., is_causal=False)[0].transpose(0, 1).reshape(hi-lo, -1))
    return torch.cat(values)
vision.VL_VISION_ATTENTION_FUNCTIONS['eager'] = cpu_attention
model = vision.MoonViT3dPretrainedModel(vision.VisionTowerConfig(cfg)).to(torch.bfloat16).eval()
weights = load_file(str(dest / 'model-00096-of-000096.selected.safetensors'))
model.load_state_dict({k.removeprefix('vision_tower.'): v for k, v in weights.items()}, strict=True)
del weights
projector = vision.PatchMergerMLPV2(vision.ProjectorConfig(cfg)).to(torch.bfloat16).eval()
weights = load_file(str(dest / 'model-00095-of-000096.selected.safetensors'))
projector.load_state_dict({k.removeprefix('mm_projector.'): v for k, v in weights.items()}, strict=True)
del weights
weights = load_file(str(dest / 'model-00001-of-000096.selected.safetensors'))
w = {k.removeprefix('language_model.model.layers.0.'): v for k, v in weights.items()}
processor = KimiK3VisionProcessor(media_proc_cfg=json.loads((assets / 'preprocessor.txt').read_text())['media_proc_cfg'])
manifest = json.loads((r / 'native_traces.json').read_text())
rows = []
for row in manifest['rows']:
    if row['name'] not in ['chat_square', 'large_observation', 'ragged_batch']:
        continue
    media = []
    for image in row['images']:
        path = root / image['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == image['sha256']
        media.append({'type': 'image', 'image': Image.open(path).convert('RGB')})
    inp = processor.preprocess(media, return_tensors='pt')
    features = projector(model(inp['pixel_values'].to(torch.bfloat16), inp['grid_thws']))
    hidden = torch.cat(features)
    eps = config['text_config']['rms_norm_eps']
    norm = hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + eps)
    norm = (norm.to(hidden.dtype) * w['input_layernorm.weight']).to(hidden.dtype)
    def linear(x, key):
        return F.linear(x, w['self_attn.' + key + '.weight'])
    old_path = root / row['trace_path']
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == row['trace_sha256']
    original = torch.load(old_path, weights_only=True)
    cu = original['cu']
    H, D = 96, 128
    def conv(x, key):
        weight = w['self_attn.' + key + '_conv1d.weight'].float()
        parts = []
        for lo, hi in zip(cu[:-1].tolist(), cu[1:].tolist()):
            y = F.conv1d(F.pad(x[lo:hi].float().T.unsqueeze(0), (3, 0)), weight, groups=H*D)
            parts.append(F.silu(y).squeeze(0).T.to(torch.bfloat16))
        return torch.cat(parts).reshape(-1, H, D)
    checks = {}
    for key in ['q', 'k', 'v']:
        value = conv(linear(norm, key + '_proj'), key)
        checks[key] = bool(torch.equal(value, original[key]))
    raw = linear(linear(norm, 'f_a_proj'), 'f_b_proj').reshape(-1, H, D)
    alpha_log = w['self_attn.A_log'][:H].reshape(1, H, 1).exp()
    gate = config['text_config']['linear_attn_config']['gate_lower_bound'] * (
        alpha_log * (raw.float() + w['self_attn.dt_bias'].reshape(1, H, D))).sigmoid()
    checks['g'] = bool(torch.equal(gate, original['g']))
    checks['beta'] = bool(torch.equal(linear(norm, 'b_proj').float().sigmoid(), original['beta']))
    assert all(checks.values()), (row['name'], checks)
    output_gate = linear(norm, 'g_proj').reshape(-1, H, D)
    path = trace_dest / (row['name'] + '_output_gate.pt')
    torch.save({'output_gate': output_gate}, path)
    rows.append({'name': row['name'], 'native_trace_path': row['trace_path'],
                 'native_trace_sha256': row['trace_sha256'], 'input_bitwise_checks': checks,
                 'output_gate_path': str(path.relative_to(root)),
                 'output_gate_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    print('TRAINED OUTPUT GATE', row['name'], checks, flush=True)
result = {'complete': True, 'rows': rows, 'capture_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'scope': 'Re-evaluated full trained vision/projector and validated first-layer QKV/gates bitwise against existing native traces; captured output gate for TP attention subgraph only.'}
(out / 'capture.json').write_text(json.dumps(result, indent=2) + '\n')
