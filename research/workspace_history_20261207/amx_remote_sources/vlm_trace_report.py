"""Render the production-trace suitability study from retained local evidence."""
from pathlib import Path
import collections, datetime, hashlib, json, os, platform
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace'); R=ROOT/'reports/vlm_production_traces'
summary=json.loads((R/'servegen_workload_summary.json').read_text()); assert summary['complete']
receipt=json.loads((R/'servegen_receipt.json').read_text()); assert receipt['complete']
agent=json.loads((R/'agentnet_summary.json').read_text()); azure=json.loads((R/'azure_summary.json').read_text())
rows=[json.loads(x) for x in (R/'servegen_requests.jsonl').open()]
assert len(rows)==summary['request_count']
assert hashlib.sha256((R/'servegen_requests.jsonl').read_bytes()).hexdigest()==summary['manifest_sha256']
commits=json.loads((R/'source_commits.json').read_text())
assert next(x for x in commits if x['source']=='servegen_commit')['commit']==receipt['revision']
classes=['text_heavy','image_heavy','mixed']; labels={'text_heavy':'Text heavy','image_heavy':'Image heavy','mixed':'Mixed'}
assert all(x['num_images']>0 and x['total_image_tokens']>0 for x in rows if x['category'] in classes)
assert all(x['total_input_tokens']==x['text_tokens']+sum(x['image_tokens']) for x in rows)
assert all(rows[i]['timestamp_s']<=rows[i+1]['timestamp_s'] for i in range(len(rows)-1))
plan=json.loads((R/'pilot_cases.json').read_text()); assert all(x['request_id'] in {z['request_id'] for z in rows} for x in plan['rows'])
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(11.0,3.0))
colors={'text_heavy':'#3c73a8','image_heavy':'#d18328','mixed':'#358773'}
rng=np.random.default_rng(20261106)
for name in classes:
 group=[x for x in rows if x['category']==name]
 selected=rng.choice(len(group),min(1200,len(group)),replace=False)
 axes[0].scatter([group[i]['text_tokens'] for i in selected],[group[i]['total_image_tokens'] for i in selected],s=5,alpha=.25,color=colors[name],rasterized=True,label=labels[name])
 for axis,key in [(axes[1],'total_input_tokens'),(axes[2],'output_tokens')]:
  values=np.sort([x[key] for x in group]);axis.step(values,np.arange(1,len(values)+1)/len(values),where='post',color=colors[name],linewidth=1.7,label=labels[name])
axes[0].set(xscale='log',yscale='log',xlabel='Text tokens',ylabel='Image tokens (all images)',title='(a) Input composition')
axes[0].legend(frameon=False,markerscale=2,loc='lower right')
for axis,title,label in [(axes[1],'(b) Input lengths','Total input tokens'),(axes[2],'(c) Output lengths','Output tokens')]:
 axis.set(xscale='log',xlabel=label,ylabel='CDF',ylim=(0,1),title=title);axis.grid(alpha=.18)
axes[1].legend(frameon=False,loc='lower right')
fig.suptitle('ServeGen reconstruction: 85,205 generated requests; not raw production records',fontsize=10,y=1.04)
fig.tight_layout();fig.savefig(R/'servegen_workload_coverage.pdf',bbox_inches='tight');fig.savefig(R/'servegen_workload_coverage.png',dpi=170,bbox_inches='tight');plt.close(fig)
pilots=[]
for p in sorted(R.glob('pilot_c*_r*.json')):
 x=json.loads(p.read_text());assert x['complete'],p
 assert x['plan_sha256']==hashlib.sha256((R/'pilot_cases.json').read_bytes()).hexdigest()
 pilots.append(x)
lines=['# VLM production traces for AMX KDA workload validation','',
 'The primary public source is **ServeGen**: a 2025 preprint and NSDI 2026 work whose `mm-image` workload is explicitly **Qwen2.5-VL-72B** (Table 1, arXiv:2505.09999v3). The paper analyzes approximately 28 million image/text requests over one month and explicitly reports text-heavy, image-heavy and intermediate mixtures (§4.2, Figure 9). This gives production evidence for the three requested workload classes. The public release supplies per-client distributions and fitted arrivals rather than original individual requests or raw images/prompts.','',
 '## Sources and date audit','',
 '| Source | Dates and provenance | Public fields | Role and limit |','|---|---|---|---|',
 '| [ServeGen](https://github.com/alibaba/ServeGen), [paper](https://arxiv.org/abs/2505.09999) | 2025 preprint; NSDI 2026; Qwen2.5-VL-72B (2025 model). Exact collection dates are unspecified in the inspected body; public times are shifted. | Text tokens, per-image token distribution, image count, output tokens, per-client rate/CV/Gamma or Weibull arrival fits. | Primary source for all three classes. Generated workload is production-derived, not an original request trace. No prompt/pixels or full original joint distribution. |',
 '| [Azure LMM / ModServe](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLMMInferenceDataset2025.md) | SoCC 2025; **collected Oct. 15–22, 2024**. | Original invocation time, number of images, total context tokens (text + image), generated text tokens. | Independent request-level structural trace. Its year label must not be interpreted as 2025 collection. Image/text token ratio and resolution are unavailable. |',
 '| [AgentNet / OpenCUA](https://huggingface.co/datasets/xlangai/AgentNet), [paper](https://arxiv.org/abs/2508.09123) | 2025 release; human computer-use recordings, with synthesized observation/thought/action text. Some task IDs indicate earlier collection. | Screenshots, ordered action history, task instructions, synthesized reasoning; metadata includes platforms and many resolutions. | Agent workload proxy and prompt reconstruction, **not production VLM request telemetry**. Reconstruct the actual history-window policy and exclude future observations/reflections from prompts. |',
 '| [VisionArena-Chat](https://huggingface.co/datasets/lmarena-ai/VisionArena-Chat) | Repository created Jan. 2025; card explicitly says conversations collected **Feb.–Sep. 2024**; paper is arXiv:2412.08687. | Real anonymized user image/chat payloads, model identity, turns, time. | Useful supplementary content source; does not satisfy a strict post-2025-collection filter. The card says single-image conversations. |','',
 'All listed facts were read from official pinned repositories/cards or paper bodies. This audit found no public source that simultaneously provides post-2025 raw production KDA-VLM conversations, pixels, session history and arrival times. ServeGen meets the modern-model and production-characterization requirements, with the release boundary above.','',
 '## Downloaded and checked','',
 f"- ServeGen revision `{receipt['revision']}`: all {len(receipt['records'])} selected upstream files passed Git blob checks; retained SHA256 receipts include every download and retry.",
 f"- Azure compressed request trace: {azure['requests']:,} rows. `{azure['text_only_requests']:,}` have no images. The schema does not allow recovering the original image fraction.",
 f"- AgentNet metadata: {agent['tasks']:,} tasks and {agent['total_steps']:,} steps, maximum {agent['max_steps']} steps per task. Resolution is available for {agent['screen_dimensions_available']:,} tasks; {agent['screen_dimensions_missing']:,} lack it in the metadata. Full screenshot archives have not been downloaded.",
 '- ServeGen and GitHub API source bytes are retained; Hugging Face requests use `hf-mirror.com` as recorded. All downloads, analysis and kernel programs run inside Docker. Host CPU/kernel settings and the existing serving containers remain unchanged.',
 '- Exact commits, image/runtime versions and CPU cgroup snapshot: `reports/vlm_production_traces/source_commits.json` and `runtime_environment.json`. The pilot calls compiled Torch operators directly; the complete SGLang services run in the preserved serving containers.','',
 '## Three reproducible classes','',
 'Let T be the number of text tokens and I the sum of all image tokens in a request. Define ρ = I/(T+I). Require at least one image and I>0 for each of the three image-involved classes. Text heavy has ρ≤0.2; image heavy has ρ≥0.8; mixed has 0.2<ρ<0.8. These are declared analysis thresholds, not labels furnished by the production system. Pure text requests are kept as a separate control.','',
 f"The unchanged upstream generator at the pinned revision, seed `{summary['seed']}`, one day and target aggregate rate 1 request/s produces **{summary['request_count']:,} reconstructed requests**. The target rate is a diagnostic scale, not the production QPS. Counts and CDFs below describe that reconstruction, not population estimates from the original 28 million requests. The upstream per-field sampling imposes correlations that cannot establish the original full joint distribution.",'',
 '| Generated class | Count | Input p50 / p90 / p99 | Output p50 / p90 / p99 |','|---|---:|---:|---:|']
for name in classes:
 x=summary['classes'][name];iq=x['quantiles']['total_input_tokens'];oq=x['quantiles']['output_tokens']
 lines.append(f"| {labels[name]} | {x['count']:,} | {iq['p50']:.0f} / {iq['p90']:.0f} / {iq['p99']:.0f} | {oq['p50']:.0f} / {oq['p90']:.0f} / {oq['p99']:.0f} |")
lines.extend(['','![Generated workload composition and length CDFs](../../reports/vlm_production_traces/servegen_workload_coverage.png)','',
 '**This public subset does not cover 128K–256K text.** The entire released text-token support ends at 4,242 tokens. The generated sample has longer total inputs from multiple images, but that does not replace long-text evidence. Native long agent histories require an additional source; deliberately extending contexts must be labelled controlled stress, not observed production traffic.','',
 '## Frozen pilot requests','',
 'Before timing, select the generated request closest to each class’s input-length p50/p90/p99. Retain its image count, per-image lengths, text/output lengths and request ID. No timing-guided selection, trimming, rounding to tile multiples or class balancing is applied.','',
 '| Case | Text tokens | Image tokens | Images | Total input | Output tokens |','|---|---:|---:|---:|---:|---:|'])
for x in plan['rows']:lines.append(f"| {x['pilot_id']} | {x['text_tokens']} | {x['total_image_tokens']} | {x['num_images']} | {x['total_input_tokens']} | {x['output_tokens']} |")
lines.extend(['','## What has been verified','',
 'The operator pilot replays these nine total-input geometries with H=96, D=128, batch=1 on our compiled AMX KDA core and outgoing-state kernels. **Activations are synthetic**; they are not captured from the original Qwen2.5-VL or from a trained K3 prompt. BF16 QKV and FP32 gates/state are seeded identically across resources. The optimized complete core is checked against the independently validated earlier AMX core over the entire sequence and against an independent FP64 prefix recurrence. Both outgoing variants and the stronger generic-lean control are checked against an independent block affine state update over the full sequence. Finite outputs/states, <2% normalized RMS error and an untouched spare state slot pass.','',
 'Seven randomized timing windows per case are single-process diagnostics. Affinity is balanced across user-supplied physical domains; LD_PRELOAD is cleared, state resets are outside timing, and the CPU cgroup has no quota/throttling in the inspected snapshot. **Short-call windows have substantial variation**, so no stable speedup or serving-SLO claim is inferred. Raw windows and absolute medians are retained instead of selecting only favorable ratios.','',
 '### Complete-core absolute latency (diagnostic)','',
 '| Cores | Case | Earlier AMX core (ms) | Optimized core (ms) |','|---:|---|---:|---:|'])
for record in pilots:
 for row in record['rows']:
  m=row['median_ms'];lines.append(f"| {record['cores']} | {row['case']['pilot_id']} | {m['core_baseline']:.3f} | {m['core_optimized']:.3f} |")
lines.extend(['','### Outgoing-state absolute latency (diagnostic)','',
 'All three use C64/V128 and AMX. Flags17 explicitly materializes weighted keys; flags16 is the stronger generic-lean direct-packing/gather control; flags28 uses paired reverse scanning and blocked delta transpose. Thus flags16 must not be called a GPU/materialized implementation. A best-of-grid baseline and three fresh-process confirmations remain necessary before promoting a performance claim.','',
 '| Cores | Case | Materialized (ms) | Generic lean (ms) | Paired/block (ms) |','|---:|---|---:|---:|---:|'])
for record in pilots:
 for row in record['rows']:
  m=row['median_ms'];lines.append(f"| {record['cores']} | {row['case']['pilot_id']} | {m['outgoing_materialized']:.3f} | {m['outgoing_generic_lean']:.3f} | {m['outgoing_fused']:.3f} |")
lines.extend(['','## Evaluation boundary and next experiments','',
 'Qwen2.5-VL uses softmax attention and does not contain KDA. It supplies a production workload distribution; it is not a model accelerated by this kernel. K3 supplies a modern KDA-VLM architecture. A faithful trained-model replay must tokenize the original messages, run its own image processor, preserve image/text interleaving and capture that model’s QKV/gates. Image token counts from Qwen2.5-VL cannot be transferred unchanged to K3 when making model-level claims. The current pilot deliberately establishes workload-shape coverage only.','',
 'For the paper, keep two experiments distinct: (1) operator replay across (T,I,B,H,C,P), independent of semantic modality; (2) trained full-layer/model inference, including actual image encoding, comparing absolute TTFT/TPOT and stage latency under mixed arrivals. Sweep balanced 32/48/64/80/96 physical cores, head counts, ragged batches and hot/cold prefixes, using three fresh processes and randomized repeated-call windows. Test threshold sensitivity (10/90, 20/80, 30/70) without retuning the kernel on evaluation requests. Arrival-rate scaling must preserve the chosen client composition, and batching must come from the scheduler rather than treating a dataset row’s image count as request batch size.','',
 'A same-length control should hold T+I, head count, batch, gates and initial state fixed while varying the workload label. KDA’s core consumes token activations and does not branch on image/text provenance, so a modality-only speedup difference is not predicted at that boundary. Differences in complete request latency arise from vision encoding, produced sequence geometry, prompt history and the KDA share of model time. This prevents crediting vision encoding or different request lengths to the KDA redesign.','',
 'The existing 48B-A3B service is a text model and cannot directly receive images. Neither this study nor its image-token manifest establishes a full-model VLM end-to-end speedup, multimodal production SLO or output-quality result.','',
 '## Reproduce','',
 'Inside the existing `amx-explore` container with the workspace at `/workspace`:',
 '```sh',
 'LD_PRELOAD= python research/kda_system/vlm_trace_fetch.py',
 'LD_PRELOAD= python research/kda_system/vlm_trace_prepare.py',
 'LD_PRELOAD= python research/kda_system/vlm_trace_pilot_worker.py --cores 32 --rep 0',
 'LD_PRELOAD= python research/kda_system/vlm_trace_pilot_worker.py --cores 64 --rep 0',
 'uv pip install --target /workspace/.cache/vlm_trace_plot_packages --index-url https://mirrors.aliyun.com/pypi/simple matplotlib==3.10.7',
 'LD_PRELOAD= PYTHONPATH=/workspace/.cache/vlm_trace_plot_packages python research/kda_system/vlm_trace_report.py',
 '```','',
 'Large raw content is kept out of the existing paper artifact. The retained trace directory contains source receipts, source cards/paper excerpts, original Azure compressed data, AgentNet metadata, generated ServeGen requests, class statistics, the frozen pilot plan and every diagnostic timing window. This task does not rebuild or change `paper/main.pdf`.',''])
(ROOT/'research/kda_system/VLM_PRODUCTION_TRACES.md').write_text('\n'.join(lines))
audit=dict(complete=True,created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),manifest_validated=True,
           positive_image_classes=classes,source_revision=receipt['revision'],generated_requests=len(rows),
           pilots=[dict(cores=x['cores'],rep=x['rep'],cases=len(x['rows']),all_checks_passed=all(z['finite'] and z['nrms']<.02 for row in x['rows'] for z in row['checks'].values())) for x in pilots],
           performance_claim=False,e2e_claim=False,model_quality_claim=False,
           excluded_sources=[dict(file='visionarena_paper.txt',url='https://arxiv.org/html/2502.08719',reason='Retrieved title is cosmology, unrelated; excluded. Correct VisionArena reference is arXiv:2412.08687.'),dict(source='WildVision 2024',reason='Predates requested window'),dict(source='MMLongBench-Write 2025',reason='Static benchmark, not production trace')])
(R/'trace_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('TRACE REPORT COMPLETE',json.dumps(audit,indent=2))
