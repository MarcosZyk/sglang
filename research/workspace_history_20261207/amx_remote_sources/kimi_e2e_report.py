"""Summarize verified full-model/text-kernel evidence without rerunning timings."""
from pathlib import Path
import json,statistics,urllib.request
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kimi_linear_e2e'
e2e=json.loads((report/'text_e2e_initial.json').read_text());batch=json.loads((report/'text_e2e_batch.json').read_text());receipt=json.loads((report/'model_receipt.json').read_text());environment=json.loads((report/'environment.json').read_text())
assert e2e['complete'] and batch['complete'] and receipt['complete']
with urllib.request.urlopen('http://127.0.0.1:30000/health',timeout=5) as response:health=response.status
with urllib.request.urlopen('http://127.0.0.1:30000/get_model_info',timeout=5) as response:model_info=json.load(response)
assert model_info['model_path'].endswith('/Kimi-Linear-48B-A3B-Instruct')
limits={}
for name in ['memory.usage_in_bytes','memory.max_usage_in_bytes','memory.limit_in_bytes']:
 p=Path('/sys/fs/cgroup/memory')/name
 if p.exists():limits[name]=int(p.read_text())
summary=dict(complete=True,health=health,model_info=model_info,memory=limits,model_revision=receipt['revision'],weight_bytes=receipt['weight_bytes'],text_cases=[],core_cases=[])
lines=['# Kimi Linear 48B-A3B: complete AMX CPU serving and text applicability','',
 'The complete trained `moonshotai/Kimi-Linear-48B-A3B-Instruct` checkpoint runs in SGLang on CPU with the experimental KDA bridge. This is a 27-layer/256-expert model, not the random four-layer integration fixture. The installed SGLang release requires process-local CPU compatibility for KDA, FP32 depthwise convolution weights, and sigmoid-gated RMSNorm. Dense projections, MoE execution, and MLA use the existing CPU/AMX paths.','',
 f"Pinned model revision: `{receipt['revision']}`. All 20 BF16 safetensors shards passed upstream LFS SHA256 checks; weight bytes: {receipt['weight_bytes']:,} ({receipt['weight_bytes']/1024**3:.2f} GiB).",'',
 '## Full-model feasibility','',
 'These are single-run feasibility checks, not a load test or proof of an SLO. Latencies include the full trained model, scheduling, and HTTP streaming. The fixed-output requests force continuation after EOS to make output lengths explicit; their continuation text is not an accuracy result. One-time trace serialization is included in the corresponding request TTFT, so those measurements are diagnostic.','',
 '| Input tokens | Output tokens | Batch | TTFT (s) | TPOT (ms) | E2E (s) |',
 '|---:|---:|---:|---:|---:|---:|']
long_path=report/'text_e2e_long128k.json'
long_e2e=json.loads(long_path.read_text()) if long_path.exists() else None
if long_e2e is not None:assert long_e2e['complete']
all_cases=e2e['cases']+(long_e2e['cases'] if long_e2e is not None else [])
for case in all_cases:
 if 'input_tokens' not in case:continue
 row={k:case[k] for k in ['input_tokens','output_tokens','batch_size','ttft_s','tpot_s','e2e_s']};summary['text_cases'].append(row)
 lines.append(f"| {row['input_tokens']} | {row['output_tokens']} | {row['batch_size']} | {row['ttft_s']:.3f} | {row['tpot_s']*1000:.2f} | {row['e2e_s']:.3f} |")
lines.extend([f"| 1024 per request | 32 per request | 2 | — | — | {batch['e2e_s']:.3f} |",'',
 f"Current container memory: {limits.get('memory.usage_in_bytes',0)/1024**3:.2f} GiB; observed cgroup peak: {limits.get('memory.max_usage_in_bytes',0)/1024**3:.2f} GiB; configured limit: 160 GiB. Serving uses 64 physical-core IDs with domain counts 22/21/21. The host also runs other workloads; affinity is not isolation.",'',
 'Simple chat responses (sanity checks, not an accuracy suite):',''])
for case in e2e['cases']:
 if 'prompt' in case:
  lines.extend([f"- {case['label']}: {json.dumps(case['generated_text'],ensure_ascii=False)}",f"  TTFT {case['ttft_s']:.3f} s; total {case['e2e_s']:.3f} s."])
  if case['label']=='amx_chinese':lines.append('  This response is factually wrong: AMX accelerates matrix multiply-accumulate; it does not turn multiplication into addition. This is a factual failure and is not evidence of preserved accuracy.')
sanity_path=report/'text_sanity.json'
if sanity_path.exists():
 sanity=json.loads(sanity_path.read_text());assert sanity['complete']
 summary['text_sanity']=sanity
 lines.extend(['','Additional ordinary requests after the 128K run returned `56` for 7×8 and `24` for 120÷5. The controlled Chinese summary retained the supplied places and days. These checks confirm basic responses; they do not establish model accuracy or equivalence to GPU outputs.',''])
 for case in sanity['cases']:lines.append(f"- {case['label']}: {json.dumps(case['text'],ensure_ascii=False)}; supplied-fact check: {'pass' if case['passed'] else 'fail'}; total {case['e2e_s']:.3f} s.")
lines.extend(['','## Pure-text KDA core comparison','',
 'The same frozen C32/mode7 policy is used for both variants. The baseline is the earlier AMX complete KDA core, and the optimized variant uses the new preparation/packing path (tune 7). Each trace contains actual activations from the first KDA layer of a full trained-model text request. Both variants are checked for finite outputs/states and normalized RMS error below 2%. Each fresh process uses nine randomized paired timing windows, with canonical state reset outside the timer. The table reports the process with the median paired speedup and its baseline/optimized latencies, so each displayed ratio corresponds to its latency pair. All per-process ratios and raw latency pairs are retained in `summary.json`. Shared-host variation and observed regressions remain part of the evidence.','',
 '| Cores | Sequence lengths | Heads | Baseline (ms) | Optimized (ms) | Speedup |','|---:|---|---:|---:|---:|---:|'])
for cores in [32,48,64,80,96]:
 records=[json.loads(p.read_text()) for p in sorted(report.glob(f'text_core_c{cores}_r*.json'))]
 assert len(records)>=2
 assert all(z['complete'] for z in records)
 for name in sorted({row['trace'] for row in records[0]['rows']}):
  rows=[next(row for row in z['rows'] if row['trace']==name) for z in records]
  rows.sort(key=lambda z:z['median_ms']['baseline']/z['median_ms']['optimized'])
  representative=rows[len(rows)//2]
  old=representative['median_ms']['baseline'];new=representative['median_ms']['optimized']
  ratios=[z['median_ms']['baseline']/z['median_ms']['optimized'] for z in rows]
  row=dict(cores=cores,lengths=rows[0]['lengths'],heads=rows[0]['heads'],baseline_ms=old,optimized_ms=new,speedup=old/new,process_speedups=ratios,process_speedup_range=[min(ratios),max(ratios)],process_count=len(rows),all_process_latency_pairs_ms=[z['median_ms'] for z in rows],statistic='Median paired per-process speedup; associated latency pair displayed')
  summary['core_cases'].append(row)
  lines.append(f"| {cores} | {row['lengths']} | {row['heads']} | {old:.3f} | {new:.3f} | {old/new:.3f}× |")
lines.extend(['','KDA operates on Q/K/V and channel gates; neither the mathematical update nor this implementation checks whether tokens came from text or images. Text applicability follows from operator semantics and is exercised here on trained pure-text requests. A universal speedup does not follow: native head count, batch geometry, token/chunk size, thread count and the fraction of total model time spent in KDA all matter. Decode already dispatches short token sequences to SIMD, so prefill improvements do not automatically imply faster TPOT.','',
 'The 96-core, two-request 1K case has a median paired speedup of 1.341× (about 25.4% less kernel latency), with three process ratios of 1.119×, 1.341× and 1.702×. This is not a stable gain of at least 30% in every repetition. The 80-core 4K case regresses, and the 96-core 4K case is nearly unchanged. These native-H32 measurements motivate further work on preparation overhead and scaling; they do not establish a full-model acceleration.','',
 'For this model, 20 FP32 KDA states occupy approximately 40 MiB per request. Seven MLA layers retain a compressed 576-element BF16 KV representation, approximately 0.984/1.969 GiB at 128K/256K. The 128K run is measured above; 256K remains a memory estimate and was not tested. The observed 128K cold TTFT of approximately 8.2 minutes does not establish a low-latency agent-serving SLO.','',
 '## Reproduction and evidence','',
 '- Container: `amx-kimi-linear`; local endpoint: `http://127.0.0.1:30180`.',
 '- Environment and image/source provenance: `reports/kimi_linear_e2e/environment.json`.',
 '- Full checkpoint receipt: `reports/kimi_linear_e2e/model_receipt.json`.',
 '- Exact launch and bridge hashes: `reports/kimi_linear_e2e/full_launch_optimized.json`.',
 '- Model responses, SSE events and raw times: `reports/kimi_linear_e2e/text_e2e_initial.json`, `text_e2e_batch.json`, `text_e2e_long128k.json`.',
 '- Additional controlled short-text responses: `reports/kimi_linear_e2e/text_sanity.json`.',
 '- Raw paired core windows and verified affinities: `reports/kimi_linear_e2e/text_core_c*_r*.json`.',
 '- Prefix-state snapshots, speculative verification and prefix-state reuse are not supported by this bridge; launch disables those paths.',
 '- Original serving playground `amx-sglang` is unchanged.','',
 'All downloads, builds, checks, serving, and analysis programs ran inside Docker. No host CPU or kernel settings were changed.',''])
(report/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'research/kda_system/KIMI_LINEAR_E2E.md').write_text('\n'.join(lines))
print('FULL MODEL SUMMARY',json.dumps({k:summary[k] for k in ['health','weight_bytes','memory','text_cases']},indent=2))
