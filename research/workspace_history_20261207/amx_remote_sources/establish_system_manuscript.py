"""One-time migration to a durable, question-oriented manuscript source."""
from pathlib import Path
assert Path('/.dockerenv').exists()
root=Path('/workspace');paper=root/'paper';p=paper/'main.tex';s=p.read_text()
backup=paper/'main.pre_presentation.tex'
if not backup.exists():backup.write_text(s)
else:s=backup.read_text()
intro=r'''\section{Introduction}
A vision language model (VLM) first converts an image into visual embeddings, then processes those embeddings together with text in a language decoder. In online image chat, a brief instruction can therefore require hundreds or thousands of decoder tokens before a response begins. A visual agent repeatedly appends screenshots or documents to a retained context. The initial processing of newly appended tokens, often called prefill, has a different shape from decode, which advances the model one generated token at a time. An inference kernel must support both regimes, but an optimization for one need not benefit the other.

Recent models combine conventional attention with recurrent attention \cite{kimi_linear,kimi_k3}. Conventional attention reads stored key/value history; recurrent attention compresses its history into a persistent matrix that is updated as new tokens arrive. We study Kimi Delta Attention (KDA), a current hybrid-model operator used by Kimi K3. In KDA, each key channel has its own forgetting gate, and a delta update corrects the prediction made by the stored state. Visual embeddings and text use the same decoder operator. The distinctive workload here is the image-token burst and its stream grouping, rather than a VLM-exclusive attention equation. The inspected K3 has 69 KDA and 24 gated multi-head latent attention (MLA) layers; its KDA layers use 96 heads of dimension 128. Bounded KDA state can help retained-context execution, while the MLA layers still store attention history.

\paragraph{Why investigate CPUs?}
Intel Advanced Matrix Extensions (AMX) add BF16 matrix multiplication to CPU cores. This makes existing CPU servers worth considering for modern inference. Chorus analyzes substantial AMX compute potential and uses resource aggregation to help satisfy serving latency targets \cite{chorus}. However, peak FLOPs do not determine operator latency: packing, vector work and memory delivery can limit how much matrix capability an implementation uses \cite{chorus,infamax}. Our local dense GEMM diagnostic reaches \GemmPeak{} TFLOP/s; this motivates studying the execution path and does not establish GPU/H20 parity. Ordinary tensor-parallel head partitioning provides deployment background. Our experiments vary local heads, as both model size and head sharding can change this geometry.

\paragraph{Why does GPU-oriented design require reconsideration?}
GPU KDA algorithms group tokens into chunks and expose matrix products through intermediate tensors \cite{kimi_linear,fla,flashkda}. This mathematical decomposition remains useful on AMX. Its execution cost changes, however: CPU vector instructions must produce channelwise weighted values, convert them, and arrange them in the packed format consumed by tile instructions. Ordinary SIMD recurrence avoids that preparation for small appends but repeatedly traverses the state. AMX accelerates matrix products after their operands are ready; it does not by itself remove the host-side producer. A head's 64 KiB FP32 state also exceeds AMX's 8 KiB tile register bank \cite{intel_amx}. Thus algorithmic equivalence does not establish an efficient operand and state interface.

\paragraph{Research question and design.}
\emph{How should channelwise decay, packed-operand construction and persistent-state updates be organized to exploit AMX on image-token bursts?} We focus on KDA's outgoing-state product, which combines each delta write with a key weighted by the subsequent channelwise decays. Our reverse scan writes the final BF16 packed operand directly and accumulates into indexed canonical FP32 state. The design removes particular weighted-matrix and state-orientation materializations. It preserves the established KDA equation; it introduces no new attention mechanism or state quantizer.

\paragraph{Contributions and evidence.}
We provide an AMX-specific operand-production implementation, an ordinary SGLang state-pool adapter, and a controlled evaluation that separates hardware enablement from the representation redesign. Seven trained image workloads span four local head counts and five balanced 32--96-core allocations. We compare a fixed candidate with tuned AMX and strong SIMD/FP32/ISA-capped controls, then test transfer to a genuine complete trained K3 decoder layer. The evidence supports a replicated gain exceeding 1.30$\times$ in specific outgoing-kernel cases, with small gains and losses at the complete-layer boundary. This locates both the optimization opportunity and its practical limit. GPU chunking, canonical state and generic packing/fusion are prior; the contribution is the channelwise KDA producer's concrete AMX operand construction and its measured scope.
'''
a=s.index('\\begin{abstract}')+len('\\begin{abstract}');b=s.index('\\end{abstract}',a)
s=s[:a]+'\n\\input{generated/abstract}\n'+s[b:]
a=s.index('\\section{Introduction}');b=s.index('\\section{Operator',a);s=s[:a]+intro+'\n'+s[b:]
# Move historical characterization intact to appendix, keeping the architecture mechanism in the main text.
a=s.index('The historical diagnostic in');b=s.index('\\subsection{Separate vector',a)
history=s[a:b]
s=s[:a]+r'''Historical phase accounting confirms substantial host preparation in the measured implementation, and same-AMX layout controls show phase-specific gains and core-level regressions. These earlier affinity/runtime records are reported in \Cref{sec:historical-architecture}. Our primary evaluation uses matched balanced-core runs to test the proposed boundary directly; it does not infer memory traffic or a hardware bottleneck from representation sizes.

'''+s[b:]
# A concise implementation section is followed by a systems-style evaluation setup and questions.
a=s.index('\\section{Implementation and Experimental Method}');b=s.index('\\section{Related Work',a)
old_method=s[a:b]
setup=r'''\section{Implementation}
The C++ extension combines SIMD channelwise/coefficient work with oneDNN BF16/FP32 batch-reduce GEMM (BRGEMM) \cite{onednn}. Persistent state remains FP32. We use PyTorch 2.14.0+cpu, oneDNN 3.12.0 and pinned SGLang v0.5.22. The ordinary CPU KDA extend import is missing in the inspected installation; a process-local adapter supplies extend/decode dispatch and the installed indexed-state contract. It supports activated and declared raw gates and rejects snapshot/speculative execution. Validation calls the installed ordinary kernel wrapper; it does not execute a complete HTTP serving scheduler.

The standalone outgoing candidate is fixed at C64. The integrated core/layer policy uses canonical AMX C32 for stream lengths above 16 and SIMD recurrence otherwise. The two candidates have different timing boundaries and are never substituted for one another. The policy was frozen on separate design seeds before the primary geometry study. Pinned revisions, source equivalence, licenses and reproduction commands are in the artifact.

\section{Evaluation}
We organize evaluation around five questions: (Q1) kernel effectiveness against CPU alternatives; (Q2) benefit beyond enabling AMX; (Q3) workload and resource sensitivity; (Q4) transfer to a complete core and trained layer; and (Q5) numerical behavior and state semantics. Each question identifies its candidate, controls and timing boundary before presenting a result.

\subsection{Experimental setup}
\paragraph{Hardware and execution.}
All programs run in Docker on one Intel Xeon 6982P-C server: 120 physical cores, 2 MiB L2 per core and 504 MiB shared L3. The container has 64 GiB memory and CPUs 8--39/48--79/88--119. We vary 32/48/64/80/96 workers, one hardware thread per physical core, balanced as 11/11/10, 16/16/16, 22/21/21, 27/27/26 and 32/32/32 across the user's physical domains 0--39/40--79/80--119. The OS exposes one logical NUMA node; the three-domain grouping is user-provided. Explicit OpenMP places and worker probes verify binding. Matched runs clear image preload, use PyTorch libgomp, and share the same runtime and state reset. Affinity does not reserve cores from other host work. Host isolation and frequency settings remain unchanged. Historical 16-worker and loopback results use different affinity/runtime and remain supplemental.

\paragraph{Image workloads and trained execution.}
\Cref{tab:workloads} defines the seven primary image cases. A complete trained 27-layer K3 vision tower and projector produce image-conditioned inputs; layer0 preparation applies trained normalization, QKV/gate projections and causal convolutions. The native processor has patch size 14 and spatial merge size two. Images are deterministic document/UI patterns. They establish reproducible geometry and activations, not a production distribution or a task-accuracy benchmark. Image-only streams initially have zero state, with no textual chat delimiters. An independent FP64 recurrence provides core references and outgoing delta rows.

\input{generated/evaluation_workloads}

The grid crosses these cases with $H=12/24/48/96$ and the five core budgets, yielding 140 image cells. Smaller heads are contiguous trained head subsets, not separately trained smaller models. A nonzero-state B4 one-token replay adds 20 cells. For transfer we execute one genuine dense decoder layer0: hidden size 7168, $H=96$, $D=128$, intermediate size 33792 and approximately 2.18 GiB trained weights. Its boundary includes all QKV/gate projections, three short convolutions, KDA, gated output norm/projection, learned Attention Residual, post norm and SiTU MLP. Three prespecified image cases (square, large observation and ragged batch) are newly captured and validated against their own oracle; a B4 replay retains both convolution and KDA state. Missing tensors are retrieved with validated HTTP byte ranges. The explicit CPU equations match the pinned upstream decoder/attention/MLP reference with GPU-only primitives replaced.

\paragraph{Timing boundaries.}
\emph{Outgoing update} begins with normalized keys, FP64-reference delta rows, activated decays and persistent state; it includes weighting, conversion, packing, state decay and update. Normalization, gate exponentiation, coefficient solve and output computation are upstream. \emph{Complete KDA core} includes those additional operations but excludes projections/convolution. \emph{Complete layer} includes all trained operations listed above. Vision/projector execution is input capture and is outside these timed decoder boundaries. A complete layer is the largest trained timed unit, not a complete model.

\subsection{Baselines and measurement protocol}
\Cref{tab:baselines} names the outgoing candidate and every control family. All use the same indexed in-place state contract. AMX-Mat and AVX-Mat materialize weighted keys and use a transposed state; Direct constructs packed operands for canonical accumulation. FP32 and SIMD provide different arithmetic/execution controls. A ``best'' control is the minimum measured median in its declared family, chosen independently per process/cell. It is a comparison envelope, not a deployed adaptive scheduler. Candidate chunk size remains fixed.

\begin{table}[t]
\centering\small
\caption{Outgoing-update comparisons. C denotes chunk length. Every control receives identical stage inputs; the candidate is excluded from CPU envelope.}
\label{tab:baselines}
\begin{tabular}{@{}p{.31\linewidth}p{.64\linewidth}@{}}\toprule
Name & Declared implementation(s)\\\midrule
Direct64 (ours) & Direct packed BF16 construction, AMX, C64\\
AMX-Mat-best & Materialized BF16 AMX, best C16/32/64\\
AVX-BF16-best & AMX disabled; materialized and direct BF16, best C16/32/64\\
FP32-best & FP32 chunk products, best C16/32/64\\
SIMD & Fused canonical vector recurrence/update\\
CPU envelope & Fastest of all 13 controls above: 3 AMX-Mat, 6 AVX-BF16, 3 FP32 and SIMD\\\bottomrule
\end{tabular}
\end{table}

For the complete core, \emph{Core-controls} contains materialized AMX C32, SIMD, and capped materialized/direct C32 alternatives. This is a C32 set, not a best-of-all-chunks core claim. For the complete layer, \emph{Layer-controls} contains materialized AMX C16/C32/C64 and SIMD, with identical remaining layer operations. The layer set does not include separate capped-ISA executions. Supplemental portable K3 C recurrence and matrix-coefficient controls are documented with the historical campaign.

Each primary cell uses three fresh processes per ISA, seven randomized timing windows and warmups. ISA groups run sequentially. State reset is outside every timed call and identical across variants; outputs/state are checked before timing. We take a median latency within each process, compute control/candidate ratios per process, then take the median of three ratios. Reported error bars show the observed process range, not confidence intervals. Geometric means (GMs) aggregate the same prespecified cases. Cross-ISA ratios match replicate indices for bookkeeping and are not within-process paired samples. A speedup of 1.30$\times$ is 30\% higher execution rate, equivalent to approximately 23.1\% lower latency.

\input{generated/evaluation_results}

'''
s=s[:a]+setup+s[b:]
# Add primary aggregation and historical provenance after the existing appendix contracts.
pos=s.index('\\section{Full Result Tables}')
appendix=r'''\section{Primary Comparisons and Complete Result Access}
The following balanced-grid table uses the same seven image cases at every point. Outgoing/AMX-Mat-best compares the fixed Direct64 candidate with the best materialized AMX C16/32/64. Outgoing/CPU envelope includes all 13 declared CPU controls. The complete-core column uses Core-controls (C32), a separate boundary and control set. Ratios below one are losses. Robust CPU wins count cases reaching 1.30 in every process ratio.
\input{generated/evaluation_full_aggregates}

All 160 image/replay cells and all 480 process ratios, absolute candidate/control latencies and selected control names are exported in \texttt{reports/kda\_system/system\_evaluation\_cells.csv} and \texttt{system\_evaluation.json}. The report \texttt{EVALUATION\_GUIDE.md} maps each question to its boundary and denominator. Raw timing windows remain in the balanced campaign files. B4 continuation and posthoc four-request layer rows appear in \texttt{complete\_layer/RESULTS.md}; posthoc cases are excluded from the primary layer aggregate. Selected weights/traces are excluded from the distributable archive and have pinned regeneration instructions.

\section{Historical Architecture Characterization}
\label{sec:historical-architecture}
'''+history+r'''
\section{Supplemental CPU Controls and Capture Details}
The historical campaign includes an independently published portable K3 C recurrence \cite{k3c}, FP32/BF16 chunk products and matrix-coefficient controls. Its portable function body is preserved and compiled with the same optimization flags; the wrapper supplies the same normalization and activated gates. Our compiler permits FMA contraction, whereas upstream requests contraction off. This is a common-compiler recurrence control, not a reproduction of that engine's bitwise behavior or serving system. A K-first SIMD control is also checked for correctness. These controls are separate from the balanced-grid families in \Cref{tab:baselines}.

All 27 vision layers and projector parameters load strictly. The official vision reference uses a CPU bidirectional SDPA fallback, checked against its eager equation on a small packed case. Selected attention preparation applies SGLang's documented narrowing of checkpoint $A_{\log}[128]$ to the first 96 heads. Newly captured balanced-runtime layer inputs differ numerically from earlier traces, so they are validated against new independent FP64 references instead of treated as bitwise repetitions. Capture diagnostics and exact source/weight receipts remain in the artifact.

'''
s=s[:pos]+appendix+s[pos:]
s=s.replace('\\section{Full Result Tables}','\\section{Historical Full Result Tables}')
# Remove duplicated boilerplate about conference acceptance; retain concrete scientific limits.
a=s.index('\\section{Limitations and Evidence Needed}');b=s.index('\\section{Conclusion}',a)
s=s[:a]+r'''\section{Limitations}
The evaluation uses one server, one software stack and deterministic image patterns. The largest trained timed unit is one genuine dense K3 decoder layer; remaining MLA/MoE layers, multi-layer numerical error and generated task quality are unmeasured. The BF16/FP32 contract is checked against explicit references, not the exact GPU normalization/rounding path. Snapshots, speculative verification, concurrent cross-call ownership and full scheduler integration remain unsupported. Fixed KDA state does not bound the complete hybrid model's history or weight memory.

The measured contribution is a workload-dependent outgoing-kernel improvement. Complete-model latency, p95/p99 TTFT/TPOT, SLO goodput, power/cost and GPU/H20 parity require a complete trained VLM and independent hardware/deployment experiments. Historical single-host loopback sharding does not supply extra node memory bandwidth or prove distributed SLOs. These limits do not replace the kernel evidence; they delimit its use in a serving claim.

'''+s[b:]
(paper/'main.source.tex').write_text(s)
# Renderer changes persist: finish/reproduce cannot revive the previous prose.
renderer=root/'research/kda_system/revise_balanced_manuscript.py'
legacy=renderer.with_name('revise_balanced_manuscript.pre_presentation.py')
if not legacy.exists():legacy.write_text(renderer.read_text())
renderer.write_text('''"""Render the canonical manuscript and evidence-derived evaluation fragments."""\nfrom pathlib import Path\nimport os, subprocess\nassert Path('/.dockerenv').exists()\nroot=Path('/workspace')\nenv=os.environ.copy();env['LD_PRELOAD']=''\nsubprocess.run(['python','research/kda_system/system_evaluation.py'],cwd=root,env=env,check=True)\nsource=root/'paper/main.source.tex'\nassert source.exists(), 'Canonical manuscript source is required; do not regenerate from historical drafts'\n(root/'paper/main.tex').write_text(source.read_text())\nprint('SYSTEM-STYLE MANUSCRIPT RENDERED FROM main.source.tex',flush=True)\n''')
print('DURABLE MANUSCRIPT SOURCE ESTABLISHED',len(s))
