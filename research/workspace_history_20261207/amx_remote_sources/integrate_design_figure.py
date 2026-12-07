"""Streamline repeated prose to make room for the design figure in eight pages.

This is a one-time canonical-source edit, not a regeneration from old drafts.
No formulas, primary timing data, baseline memberships or numerical results change.
"""
from pathlib import Path
assert Path('/.dockerenv').exists(), 'Run inside Docker'
root=Path('/workspace')
changes={
 'paper/mechanism_model.source.tex':[
  ('Given the upstream deltas, both orientations compute the same update. ', ''),
  ('The term $b_vD_k$ counts state decay for a tile of $b_v$ rows. Here $\\mathcal R(F,Q)=\\max(F/\\pi,Q/\\beta)$ is a calibrated region-cost approximation, with effective compute rate $\\pi$ and bandwidth $\\beta$ at the declared memory interface. $\\ell_g$ covers fragment conversion/layout work; $\\omega_g$ is possible pipelining overlap, bounded by the smaller region cost. $\\Lambda_g$ covers launches. Global intermediate operands and required state snapshots belong in $Q$, not in free on-chip reuse. Fusion may reduce these interfaces while increasing register pressure and reducing $P_g$. Thus the GPU design objective balances tile occupancy, reuse and fragment conversion. No positive overlap or GPU latency is assumed.',
   '$b_vD_k$ counts state decay. The region approximation $\\mathcal R(F,Q)=\\max(F/\\pi,Q/\\beta)$ uses effective compute and interface-bandwidth rates. $\\ell_g$ covers fragment conversion; $\\omega_g$ is overlap bounded by the smaller region cost; $\\Lambda_g$ covers launches. Global intermediates and required snapshots enter $Q$. Fusion can reduce them while lowering $P_g$ through register pressure. The GPU objective balances residency, reuse and conversion; no positive overlap or GPU timing is assumed.'),
  ('Our BRGEMM interface consumes prepared memory operands. The host must scan gates, convert values and construct BF16 pair-interleaved B; it then invokes matrix execution. This dependency is a property of this implementation, not a hardware prohibition on AMX/AVX overlap \\cite{intel_amx}. A 64~KiB head state exceeds the 8~KiB tile bank but can remain in CPU caches; tile capacity does not imply DRAM traffic.',
   'Our BRGEMM consumes memory operands prepared by host scan, conversion and pair interleaving (\\cref{fig:kernel-design}). This implementation dependency does not prohibit hardware AMX/AVX overlap \\cite{intel_amx}. A 64~KiB head state exceeds the 8~KiB tile bank but can remain in CPU caches; capacity alone does not imply DRAM traffic.'),
  ('$\\sigma$ covers entry/scheduling, $a_0$ scratch setup, and $s$ the representation choice. Each $\\tau_j$ sums producer/format, state-decay and matrix regions over ordered chunks, plus its state-interface cost. SIMD/shuffle and cache-interface rates differ from TMUL rates. A conventional SIMD recurrence avoids tile preparation but performs state work per token. The minimum over these mappings, rather than matrix FLOPs alone, determines the short-append crossover. Ragged streams use the maximum assigned work in \\cref{eq:cpu-model}; replacing it by average work loses imbalance.',
   '$\\sigma$ covers entry/scheduling, $a_0$ scratch setup, and $s$ representation. Each $\\tau_j$ sums ordered-chunk producer/format, state-decay, matrix and state-interface costs at distinct effective rates. SIMD recurrence avoids packing but traverses state per token; the complete costs determine the short-append crossover. Ragged inputs require maximum assigned work in \\cref{eq:cpu-model}, rather than average work.'),
  ('For a full-chunk stream, the materialized CPU control adds FP32 weighted-key and delta matrix passes, $8L(D_k+D_v)$ logical read/write bytes, and a transpose/restore pair, $16D_kD_v$ bytes. These are code-level interfaces, not measured cache misses. Its transpose pair occurs once per head invocation, not once per chunk. Direct construction removes those full-matrix interfaces, but retains an odd-row temporary, common zero fills, required BF16 packing and strided delta gathering. A cost approximation is',
   'At full chunks, the materialized CPU control adds $8L(D_k+D_v)$ logical bytes for FP32 weighted-key/delta passes and $16D_kD_v$ for one transpose/restore pair per head invocation. These are representation interfaces, not measured cache misses. Direct retains odd-row staging, common zero fills, BF16 packing and delta gather. Approximate the difference as'),
  ('The task model predicts all 1,680 previously recorded callback assignments, including the 48-worker plateau at nominal 64/80 cores for B1/H96. A fresh 15-process study isolates weighted-key materialization while holding canonical state, delta gather, BRGEMM and scratch fixed. At C64, its 20 cell-median ratios are \\ModelWeightMin{}--\\ModelWeightMax{}$\\times$: weighted-key fusion alone is modest. The larger Mat/Direct difference also contains delta materialization, state access and matrix orientation. These components must not all be credited to weighted-key fusion. All new observations, a limited CPU calibration check, tail/precision analysis and model assumptions are separate in \\cref{sec:model-details}; the primary 140-cell claims are unchanged.',
   'The model matches 1,680 recorded callback assignments, including B1/H96\'s 48-worker plateau at nominal 64/80 cores. A fresh 15-process control holds canonical state, delta gather, BRGEMM and scratch fixed: C64 weighted-key-only ratios are \\ModelWeightMin{}--\\ModelWeightMax{}$\\times$ over 20 cells. This modest effect does not explain the larger Mat/Direct difference, which also changes delta materialization and state/matrix orientation. Separate raw data, limited CPU calibration and precision/assumption checks appear in \\cref{sec:model-details}; primary claims are unchanged.')
 ],
 'paper/main.source.tex':[
  ('The distinctive workload here is the image-token burst and its stream grouping, rather than a VLM-exclusive attention equation. ', 'We target image-token bursts and stream grouping. '),
  ('We provide separate GPU/AMX mechanism models, an operand/state-interface implementation, and controlled checks that separate hardware enablement from representation choices. A fresh same-direction ablation finds that weighted-key fusion alone is modest; the combined path includes delta preparation and state/matrix orientation. Seven trained image workloads span four local head counts and five balanced 32--96-core allocations. We compare a fixed candidate with tuned AMX and strong SIMD/FP32/ISA-capped controls, then test transfer to a genuine complete trained K3 decoder layer. The evidence supports a replicated gain exceeding 1.30$\\times$ in specific outgoing-kernel cases, with small gains and losses at the complete-layer boundary. This locates both the optimization opportunity and its practical limit. GPU chunking, canonical state and generic packing/fusion are prior; the contribution is the modeled channelwise KDA operand/state interface and its measured scope.',
   'We contribute GPU/AMX mechanism models, an operand/state-interface implementation, and same-ISA and ISA-capped controls. Seven trained image workloads span four local head counts and five balanced 32--96-core allocations, with transfer tested on one genuine trained K3 decoder layer. Replicated gains exceed 1.30$\\times$ in specific outgoing-kernel cases; complete-layer gains and losses remain small. A same-direction control shows modest weighted-key-only gains, so combined benefits include delta preparation and state/matrix orientation. Chunking, canonical state and generic fusion are prior; our contribution is the modeled channelwise AMX interface and its measured scope.'),
  ('This contract permits parallelism over independent sequence/head tasks without a state-pool clone. It assumes the caller supplies exclusive ownership across simultaneous invocations; the operator is not a cross-call locking service.',
   'Independent sequence/head tasks run without pool cloning. The caller must ensure exclusive ownership across simultaneous invocations.'),
  ('Ordinary head sharding partitions this state independently; the row output projection requires a sum in a distributed deployment. Our primary shapes describe local operator geometry, regardless of how a model or deployment produces that geometry.',
   'Head sharding partitions this state; distributed row output projection requires a sum. Primary shapes describe local geometry.'),
  ('The native processor has patch size 14 and spatial merge size two. Images are deterministic document/UI patterns. They establish reproducible geometry and activations, not a production distribution or a task-accuracy benchmark. ', ''),
 ],
 'paper/evaluation_results.source.tex':[
  (' The figure exposes which CPU alternatives are competitive instead of combining them into an unexplained ratio.', ''),
  ('\\Cref{fig:kernel} reports absolute latency for every image workload at the model\'s native $H=96$ and 32 balanced cores. AMX-Mat-best, FP32-best and AVX-BF16-best each select the fastest declared control in that family; CPU envelope selects across all families. Candidate C64 remains fixed. This resource view is accompanied by the complete 140-cell grid in Q3.',
   '\\Cref{fig:kernel} uses native $H=96$, 32 balanced cores and the declared family envelopes. Candidate C64 is fixed; Q3 covers all 140 cells.'),
  (' The capped Direct64 control is itself competitive and remains in CPU envelope.', ' The capped Direct64 remains in CPU envelope.'),
  (' The experiment measures the combined reverse scan, conversion, packing and orientation redesign; it does not independently attribute a gain to each step or establish a cache/LFB bottleneck.',
   ' This ablation measures combined representation changes, rather than isolating each component or a cache/LFB bottleneck.'),
  (' Both the candidate and baseline become faster at 96 cores even when their speedup gap shrinks. Individual timings, all heads and original windows are retained in the appendix and CSV exports.',
   ' Appendix tables and CSVs retain all heads and raw timings.'),
  ('\\Cref{tab:transfer} gives each boundary its own labeled aggregate; individual primary cases and process ranges appear in \\Cref{fig:layer-detail} in the appendix.',
   'Aggregates are in \\cref{tab:transfer}; cases and process ranges are in \\cref{fig:layer-detail}.'),
  ('\\Cref{fig:layer} averages per-window fractions of measured sequential wall time, so the fractions sum to one. It is not a utilization measurement or an additive estimate reconstructed from independent component medians.',
   '\\Cref{fig:layer} averages sequential per-window fractions that sum to one; it does not measure utilization.'),
  ('New balanced-core captures have their own independent references; new-run numerical gates and provenance are audited separately. All ordinary controls share the indexed in-place contract. The pool-cloning adapter is only a supplemental integration ablation, excluded from primary denominators.',
   'Balanced-core captures use independent references and audited provenance. All ordinary controls share indexed in-place state; pool cloning is supplemental and excluded from primary denominators.')
 ]
}
for rel, replacements in changes.items():
 p=root/rel
 text=p.read_text()
 for old,new in replacements:
  if old not in text:
   # An earlier canonical revision may already have removed this redundant sentence.
   if new in text or not new:
    continue
   raise RuntimeError('Missing exact prose: '+rel+' '+old[:80])
  assert text.count(old)==1, (rel,old[:80])
  text=text.replace(old,new)
 p.write_text(text)
print('CANONICAL PROSE STREAMLINED; formulas and benchmark evidence preserved')
