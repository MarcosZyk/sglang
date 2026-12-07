"""Apply final concise prose and historical scope without changing evidence/style."""
from pathlib import Path
assert Path('/.dockerenv').exists()
root=Path('/workspace');p=root/'paper/main.source.tex';t=p.read_text()
a=t.index('The C++ extension combines',t.index(r'\section{Implementation}'));b=t.index(r'\section{Evaluation}',a)
t=t[:a]+r'''The isolated C++ extension uses SIMD and oneDNN BF16/FP32 BRGEMM \cite{onednn}; state remains FP32. Runtime versions are PyTorch 2.14.0+cpu, oneDNN 3.12.0 and SGLang v0.5.22. A process-local adapter supplies the missing ordinary CPU KDA extend/decode import and indexed-state semantics. Installed-wrapper validation excludes the HTTP scheduler and snapshots/speculation.

Outgoing configuration is calibrated and frozen before evaluation. Complete-core/layer execution separately uses C32, SIMD for streams of at most 16 tokens, and three format/producer changes at whole-head granularity. Original source, binary, policies and timings remain controls; the artifact pins revisions, policy hashes and reproduction commands.

''' +t[b:]
a=t.index('We organize evaluation around five questions:');b=t.index(r'\subsection{Experimental setup}',a)
t=t[:a]+'Five questions test kernel effectiveness, mechanism attribution, model/search-space coverage, core/layer transfer and numerical/serving semantics.\n\n'+t[b:]
a=t.index('The grid crosses these cases');b=t.index(r'\paragraph{Timing boundaries.}',a)
t=t[:a]+r'''Seven images, H12/24/48/96 and five core budgets give 140 cells; smaller heads are contiguous trained subsets, not separately trained models. A B4 one-token nonzero-state replay remains supplemental. The complete trained dense layer0 has hidden size 7168, H96, D128, intermediate size 33792 and approximately 2.18 GiB weights. It includes QKV/gate projections, three convolutions, KDA, gated norm/output projection, learned Attention Residual, post norm and SiTU MLP. Three image captures and retained convolution/KDA replay are independently validated. CPU equations match the pinned upstream reference with GPU primitives replaced; weight-range provenance is retained.

''' +t[b:]
a=t.index('Core-controls and Layer-controls');b=t.index(r'\input{generated/evaluation_results}',a)
t=t[:a]+r'''Core-controls and Layer-controls include the previous C32/SIMD policy, materialized C16/32/64 and SIMD, with remaining operations identical. Stress uses ten uncapped controls; capped and generic-lean supplements cover trained images. Historical controls retain their original membership.

Kernels use three fresh processes, two warmups and seven randomized windows; layer tests use one warmup and three windows. Checks precede timing; resets are excluded and ISA campaigns sequential. Cell speedup is the median of three process-median ratios; bars show process ranges. Cross-ISA matching is bookkeeping, not within-process pairing. GMs aggregate identical cases; 1.30$\times$ means 23.1\% lower latency.

''' +t[b:]
# Scope older implementation descriptions explicitly.
t=t.replace(r'\section{Supplemental Design and Detailed Positioning}',r'\section{Historical Design and Detailed Positioning}'+'\n'+r'This section retains the original full-head implementation and policy. New row tiling and workspace changes are in \Cref{sec:optimality-details}.')
t=t.replace(r'\section{Design and Negative Cases}',r'\section{Historical Design and Negative Cases}')
t=t.replace(r'\section{Architecture and Workload Comparison}',r'\section{Historical Architecture and Workload Comparison}'+'\n'+r'This table describes the original C64/full-head path; the new conditional configuration is analyzed in \Cref{sec:optimality-details}.')
t=t.replace(r'\subsection{Correctness contracts}',r'\subsection{Original correctness contracts}'+'\n'+r'These contracts describe the retained original extension; new C128/value-row choices and validation are specified in \Cref{sec:optimality-details}.')
p.write_text(t)
p=root/'paper/optimality_details.source.tex';t=p.read_text();a=t.index(r'\subsection{Relation to FSA')
t=t[:a]+r'''\subsection{Configuration-selection overhead}
Kernel timing excludes metadata selection. The original Python scan materialized all repeated task records and took 0.236--3.014 ms cold on five retained shapes, enough to exceed small kernels. An equivalent dispatcher uses prefix sums over equal task runs and examines sequence/block boundaries, requiring $O(B)$ metadata work per configuration. It preserves every predicted count and choice; 87,975 equivalence checks span empty/ragged and randomized shapes. Cold selection is 0.050--0.130 ms and cached lookup 0.000086--0.000092 ms on the same five shapes. The frozen model/policy is unchanged. These are metadata-only measurements, excluding boundary extraction, library loading, scheduler/HTTP and kernel execution; caching does not eliminate first-use overhead. Separate source hashes and both overhead receipts remain in the artifact.

''' +t[a:];p.write_text(t)
print('PROSE CONDENSED; HISTORICAL SCOPE AND DISPATCH BOUNDARY CLARIFIED')
