from pathlib import Path
import json,math,statistics,datetime
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system';s=json.loads((r/'summary.json').read_text());m=json.loads((r/'metrics.json').read_text());scale=json.loads((r/'scaling_summary.json').read_text());ph=json.loads((r/'phase_profile.json').read_text());arch=json.loads((r/'architecture_characterization.json').read_text());tp=json.loads((r/'tp/summary.json').read_text());a=[x for x in s['native'] if x['threads']==16];b=[x for x in s['native'] if x['threads']==64]
def gm(x):return math.exp(statistics.mean(math.log(v) for v in x))
g16=gm([x['update_speedup'] for x in a]);g64=gm([x['update_speedup'] for x in b]);robust=sum(x['update_range'][0]>=1.3 for x in a)
ph['boundaries']={'mode0':'weighted_operand and delta_pack include direct preparation; brgemm is already-packed BRGEMM','mode3':'weighted_operand materializes FP32 operands; brgemm includes the generic mm helper BF16 packing plus BRGEMM','interpretation':'Component names are not identical pure-matmul boundaries across modes. Direct-mode prep fractions are valid accounted worker-time fractions, not wall-clock/utilization fractions.'};(r/'phase_profile.json').write_text(json.dumps(ph,indent=2)+'\n')
fused16=next(x for x in ph['rows'] if x['threads']==16 and x['mode']==0)['summed_worker_ns'];prep=(fused16['weighted_operand']+fused16['delta_pack'])/sum(fused16.values())
rows=[]
for x in a:
 rows.append(f"| {x['case']['name']} | {'+'.join(map(str,x['case']['lengths']))} | {x['update_cpu_ms']:.3f} | {x['update_ms']:.3f} | {x['update_speedup']:.3f}× | {x['update_range'][0]:.3f}–{x['update_range'][1]:.3f} |")
text=f'''# AMX KDA: implemented study and ICML working paper

The supported contribution is **direct canonical outgoing-state execution for KDA at a 16-worker budget**. Seven image workloads processed through pinned trained K3 vision/projector/first-attention weights achieve **{min(x['update_speedup'] for x in a):.2f}–{max(x['update_speedup'] for x in a):.2f}× median kernel speedup**, geometric mean **{g16:.3f}×**, against the best tested SIMD/FP32/AMX-disabled BF16 controls. **{robust}/7** exceed 1.30× in all three process ratios. The 64-worker geometric mean is **{g64:.3f}×** with regressions. This establishes a qualified kernel regime, not a universal AMX or full-model advantage.

The deliverables are the [ICML-format source](../../paper/main.tex), [PDF](../../paper/main.pdf), [implementation and reproduction guide](README.md), [full result tables](../../reports/kda_system/results.md), and [machine-readable summary](../../reports/kda_system/summary.json), [audited archive](../../reports/kda_system/amx_kda_icml_artifact.tar.gz), and [workspace audit](../../reports/kda_system/final_audit.json). The PDF is a complete working research draft. Full trained-model quality and request-level SLO evidence remain necessary before submission readiness.

## Story and research position

K3's 69 KDA layers process both visual embeddings and text; its 24 MLA layers retain a different attention history. KDA is shared with LLMs. We target image observation bursts and subsequent retained-state appends, rather than claiming a VLM-only equation. The native processor maps the tested image resolutions/aspects to 64–1024 visual tokens, and image count/request grouping determines independent state ownership.

The architecture mismatch is the operand-production boundary: channelwise weighting and persistent-state products must pass through BF16 conversion and VNNI pair layout before AMX multiplication. GPU chunk factorization, CPU recurrence and GPU canonical `[V,K]` state already exist. We join the reverse decay scan, conversion and pair interleaving directly into AMX operands. At 16/64 workers the same-AMX materialized/direct outgoing geometric means are **{arch['same_amx_native'][0]['outgoing_materialized_over_direct_gm']:.3f}× / {arch['same_amx_native'][1]['outgoing_materialized_over_direct_gm']:.3f}×**. The corresponding complete-core orientation ratios are **{arch['same_amx_native'][0]['core_materialized_over_canonical_gm']:.3f}× / {arch['same_amx_native'][1]['core_materialized_over_canonical_gm']:.3f}×**. This isolates a phase-specific redesign and retains the canonical-gather regressions.

Chorus supplies architectural characterization and custom attention/MoE/collective execution prior. InfAMAX's verified abstract identifies memory delivery/LFB pressure and NUMA coordination, with tile pipelining and adaptive prefetching. Those generic principles are credited, not claimed as new. InfAMAX full text remains unavailable after retries, so exact implementation overlap is unresolved. Intel's primary manual permits host/AMX interleaving and parallel AVX-512 resource use; our design concerns actual producer dependencies, not a universal prohibition on overlap. See [the architecture review](ARCHITECTURE.md).

CACPU evaluates causal softmax attention, not channelwise delta feedback. Its equation cannot directly execute KDA. Its packing, cache and scheduling principles remain relevant and can transfer. Likewise, GDN's scalar-decay Gram shortcut fails for unequal per-channel decays: basis keys would require one scalar to equal two distinct channel factors. This is an operator-assumption distinction, not proof that all prior architectural techniques are unusable.

The bounded literature/source review found no AMX-specific KDA execution design in the inspected bodies. We make no exhaustive absence or first-paper claim. FLA/FlashKDA chunking/rescaling and canonical state, CPU recurrence, Chorus/CACPU architecture methods, InfAMAX memory-delivery policies, SME layout policies, and DAMP precision/state techniques are credited. InfAMAX was screened by abstract only. See [the bounded literature review](LITERATURE.md) and the manuscript references.

## Implemented design

```mermaid
flowchart LR
  I[Images] --> P[Native processor and trained MoonViT]
  P --> V[Trained projector]
  V --> Q[Layer0 norm, QKV convolution and gates]
  Q --> C[SIMD coefficients and triangular solve]
  S[Indexed FP32 state pool] --> C
  C --> D[Delta rows and activated decay]
  D --> A[Direct BF16/VNNI operand construction]
  A --> M[AMX outgoing state update]
  M --> S
```

The C++ forward API updates live slots in place, returns a state alias, skips−1 slots with zero output, preserves unused slots, and rejects duplicate live slots before mutation. Empty streams and strided QKV are supported. Ownership across simultaneous invocations remains the caller's responsibility. The policy uses SIMD for length<=16 and canonical C32 AMX otherwise, frozen on separate design seeds.

The outgoing API receives normalized keys, actual delta rows and activated alpha. It computes `S_out = S_in * column_decay + Delta^T @ K_weighted` directly into `[V,K]`. Reverse weighting and BF16 pair interleaving avoid a live FP32 weighted matrix and FP32 state transpose. Delta columns are gathered into the A operand. Persistent state remains FP32. A common scratch allocation is still shared with the complete core; the implementation does not claim minimum allocated workspace or measured DRAM traffic.

The experimental SGLang adapter exercises the actual installed ordinary extend/decode wrapper. It supports raw safe/unbounded gates and beta sigmoid. It explicitly disables snapshot capability and rejects speculative/tracking requests before mutation. This is kernel-interface integration, not a full K3 HTTP server.

## Native result at the qualified resource budget

| Image case | Packed lengths | Best CPU ms | AMX C64 ms | Median ratio | Three-process range |
|---|---:|---:|---:|---:|---|
'''+'\n'.join(rows)+f'''

![Native speedups, all resource cells](../../reports/kda_system/native_speedup.png)

The strongest denominator includes tuned SIMD, the published portable recurrence, FP32 products, matrix-coefficient controls, and all relevant AMX-disabled BF16 variants. C16/32/64 are checked. CPU controls share indexed in-place state semantics; full-pool cloning is excluded from the main denominator.

The complete-core native range is **{m['macros']['NativeCoreRange'].replace('$'+chr(92)+'times$','×')}**, with geometric mean **{m['native_core_gm']:.3f}×**. There is no 30% complete-core claim. The headline stage uses C64 while the integrated policy uses C32 because larger chunks increase coefficient/solve cost; C64 complete-core variants are also measured. This prevents treating the isolated stage gain as the default serving gain.

All 40 synthetic and 14 native case/resource cells remain in the result tables, including short appends, smaller head groups, ragged batches, pool-capacity cells, and 64-worker regressions. A supplemental 1/4/16/32/64 sweep uses one fixed trained1024-token image trace with three processes per ISA and no candidate retuning.

## Correctness and trained evidence

The implementation passes155 independent mathematical-oracle checks and33 installed-wrapper/continuation/causality/rejection checks. Native first-attention output/state normalized RMS maxima are **{m['macros']['NativeOutputError']}% / {m['macros']['NativeStateError']}%**; after the trained output norm/gate/projection the maximum is **{m['macros']['NativeProjectedError']}%**.

Trained evidence uses the complete 27-layer vision tower and projector plus first-layer input norm, QKV projections, causal short convolution, safe gates, core and output projection. All vision/projector parameters load strictly from pinned selective tensors. The checkpoint's 128-entry A_log is narrowed to 96 as SGLang's actual loader specifies. Streams contain deterministic images and start with zero conv/recurrent prefixes. Other decoder layers, MLP/MoE, MLA, textual delimiters, output head, and answer generation are absent. Numerical agreement here is not task-level quality.

128K/256K operator histories with 512/1024 append and one-token streams pass. Maximum measured difference from the previously FP64-validated FP32 chunk control is **{m['macros']['HistoryError']}%** normalized RMS. Replayed image activations and slow/mixed synthetic stress test state continuation; predetermined one-token inputs are not generated answers. The KDA state is 6 MiB per layer/request; full-model history and weights are not bounded by that result.

The direct 16-worker instrumented kernel spends approximately **{prep*100:.1f}%** of its accounted worker time on weighting and operand packing. This is not a critical-path, utilization, or DRAM-traffic percentage. The materialized control's `brgemm` timing includes helper packing; phase boundaries are documented explicitly. Dense BF16 GEMM reaches **{m['macros']['GemmPeak']}TFLOP/s** with permitted cores in a separate single-process diagnostic. No H20/GPU comparison is measured.

## Tensor-parallel deployment setting

Chorus §4.3 motivates distributed TP to aggregate single-layer bandwidth and compute while bounding serial/collective costs. We adopt TP as a deployment setting, not a new partitioning or communication algorithm. Plain SGLang attention TP shards the96 KDA heads: TP1/2/4/8 yields96/48/24/12 heads per rank and6/3/1.5/0.75MiB active FP32 state per layer/request/rank. KDA needs no collective inside its head-local recurrence; the row output projection is summed at the attention boundary.

The new [TP design](TP_DESIGN.md) and [TP results](../../reports/kda_system/tp/RESULTS.md) include **{tp['trial_group_count']} trial groups / {tp['rank_process_count']} rank processes**. Three trained image cases recapture the output gate and match QKV/gates bitwise to the original traces. Per-rank kernel and installed-wrapper outputs/state, chunk-boundary continuation and the trained norm/gate/row projection plus BF16 AllReduce are validated. Two B1/B4 one-token cases replay predetermined activations after retained state; they are not generated tokens.

![TP kernel and projected-core ablations](../../reports/kda_system/tp/tp_characterization.png)

Fixed-total64 trials use TP1/2/4/8 with64/32/16/8 workers/rank. Fixed16-per-rank trials use TP1/2/4 and16/32/64 aggregate workers. Both run on the current single socket with disjoint rank affinity and Gloo loopback. They test local heads and communication exposure, without adding node bandwidth. Outgoing and projected-core boundaries are reported separately with negative cases. The projected boundary excludes input projection/convolution, MLA/MoE and full serving. Isolated AllReduce times are not additive critical-path shares.

Real multi-node SLO verification still requires actual nodes/network, a full pinned VLM, per-node memory/weight residency, supported128K/256K contexts, generated512/1024 outputs, task quality, TTFT/TPOT tails and SLO-attaining goodput. Local kernel times cannot be divided by TP width or multiplied by layer count to establish these. Chorus's75ms target is a prior reference, not a measured K3 result.

## Reproducibility and remaining evidence

All programs, builds, subgraph inference, downloads, plots, and TeX run inside Docker. Host use is Docker orchestration/environment inspection. CPU affinity 32–95 and 64 GiB are recorded; affinity does not reserve cores, and no host isolation/frequency changes are made. Each primary condition has three sequential processes per ISA, seven randomized windows, identical state reset outside each timed call, and numerical checks before timing.

Exact commits, model revision, image/config digests, selected-weight byte ranges/hashes, retries/mirrors, package versions, source/binary receipts, native input images, raw windows, and emitted AMX/AVX512 instructions are retained. The CPU baseline is Apache-2.0; its LICENSE/NOTICE are included. One incorrect MIT attribution comment was corrected after measurement, with an exact comment-only source-equivalence receipt. No executable code, compiled binary, candidate parameters, or timing values changed.

The remaining scientific gates are full/multi-layer trained activations or a complete VLM, GPU BF16-normalization contract comparison, diverse task quality, independent hardware, full scheduler/snapshot support if claimed, and request-level latency/throughput/memory SLO. The current draft makes none of those unmeasured claims. The user's >=1.30× single-kernel performance gate is met in a current trained VLM subgraph regime.
'''
(root/'research/kda_system/REPORT.md').write_text(text)
ledger={'complete':True,'claims':[{'claim':'Current K3 image-conditioned KDA stage at16 workers exceeds1.30x','status':'measured','evidence':['reports/kda_system/native_traces.json','reports/kda_system/summary.json'],'median_geomean':g16,'all_replicate_passes':robust,'scope':'C64 outgoing stage only; best tested CPU including ISA-disabled BF16'},{'claim':'Complete core or full serving improves30%','status':'not established','scope':'Native core max median below1.30x; full model unmeasured'},{'claim':'AMX wins at all worker counts','status':'contradicted','scope':'64-worker native regressions retained'},{'claim':'Same-AMX outgoing producer redesign at16 workers','status':'measured','evidence':['reports/kda_system/architecture_characterization.json','reports/kda_system/summary.json'],'median_geomean':arch['same_amx_native'][0]['outgoing_materialized_over_direct_gm'],'scope':'Geometric mean of seven per-case median materialized/direct ratios; BF16 and AMX on both paths; not all cases exceed1.30x'},{'claim':'AMX-specific KDA gap in literature','status':'bounded review observation','scope':'Chorus and Intel full text reviewed; InfAMAX verified abstract only; exact InfAMAX overlap unresolved; no exhaustive first claim'},{'claim':'Trained model answer quality/SLO/H20 parity','status':'unmeasured','scope':'First attention subgraph and operator histories do not establish these'},{'claim':'Ordinary SGLang kernel state semantics','status':'validated','scope':'Packed extend/decode; no snapshots/speculative or full scheduler claim'},{'claim':'128K/256K full agent context serving','status':'unmeasured','scope':'Only KDA operator history tested'},{'claim':'Head-TP kernel and projected-output semantics','status':'validated','evidence':['reports/kda_system/tp/capture.json','reports/kda_system/tp/summary.json'],'scope':'Single-host disjoint affinity, actual ordinary SGLang kernel wrapper and explicit trained row projection/BF16 Gloo reduction; no full stage scheduler or extra node bandwidth'},{'claim':'Multi-node AMX TP meets VLM SLO','status':'unmeasured','scope':'Real multi-node hardware/transport and full trained VLM not executed; TP is an existing deployment mechanism'},{'claim':'ICML submission readiness or acceptance','status':'not established','scope':'Complete working draft; scientific gates remain'}]};(r/'claim_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
p=root/'README.md';old=p.read_text();marker='**Active research artifact:**' if '**Active research artifact:**' in old else '**Active research candidate:**';start=old.index(marker);stop=old.index('\n\n',start);new='**Active research artifact:** [AMX KDA implementation, trained-image experiments and ICML working paper](research/kda_system/REPORT.md). At 16 workers, seven K3 image subgraphs show 1.41–1.53× outgoing-state-kernel medians against strong CPU controls; all seven pass 1.30× in each process replicate. The 64-worker study retains regressions. Full-model quality and serving SLO remain open.';p.write_text(old[:start]+new+old[stop:])
print('Final report and claim ledger written')
