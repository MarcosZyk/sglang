"""Integrate the new model-guided campaign into canonical paper sources."""
from pathlib import Path
import json,shutil
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality'
archive=root/'reports/kda_system/amx_kda_icml_artifact.tar.gz';prior=archive.with_name('amx_kda_icml_artifact.pre_optimality.tar.gz')
if archive.exists() and not prior.exists():shutil.copy2(archive,prior)
p=root/'paper/main.source.tex';t=p.read_text()
if '\\input{generated/optimality_macros}' not in t:t=t.replace('\\input{generated/mechanism_model_macros}','\\input{generated/mechanism_model_macros}\n\\input{generated/optimality_macros}')
def between(begin,end,new):
 global t
 start=t.index(begin);stop=t.index(end,start);t=t[:start]+new+'\n\n'+t[stop:]
between('\\paragraph{Research question and design.}','\\paragraph{Contributions and evidence.}',r'''\paragraph{Research question and design.}
\emph{How should channelwise operands, persistent state and task granularity be organized for AMX image-token bursts?} GPU cooperative tiles balance residency and fragment interfaces; CPU execution must also pay for memory-resident operands, scratch and finite independent tasks. Our CPU model exposes a crossover between value-row parallelism and duplicated weighting/calls, as well as different outgoing/core chunk optima. We implement three producer/format/workspace changes and select outgoing configurations with a calibrated finite-space objective, preserving the KDA equation.''')
between('\\paragraph{Contributions and evidence.}','\\input{kernel_design_figure.source}',r'''\paragraph{Contributions and evidence.}
We contribute GPU/CPU mechanism models, an AMX operand/state implementation, and a frozen model-selected configuration policy. Seven trained image geometries span four local head counts and five balanced 32--96-core budgets. Evaluation times every feasible chunk/tile choice, all mechanism combinations and strong same-ISA/capped controls, with transfer to one genuine trained decoder layer. It reports raw latency, prediction failures and oracle regret. Canonical state, value tiling and generic fusion are prior; our contribution is their channelwise CPU interface and conditional selection, not a new attention algorithm.''')
between('\\section{Implementation}','\\section{Evaluation}',r'''\section{Implementation}
The C++ extension combines SIMD channelwise/coefficient work with oneDNN BF16/FP32 BRGEMM \cite{onednn}; persistent state remains FP32. PyTorch is 2.14.0+cpu, oneDNN 3.12.0 and SGLang v0.5.22. The inspected installation lacks the ordinary CPU KDA extend import, so a process-local adapter supplies extend/decode and indexed-state semantics. Validation calls the installed wrapper, not a complete HTTP scheduler. Snapshot/speculative execution is rejected.

The new outgoing configuration selects C16/32/64/128 and value rows16/32/64/128 after calibration. Selection precedes kernel timing; every chosen configuration is fixed across evaluation replicates. Complete-core/layer execution separately retains C32 and SIMD for streams of at most 16 tokens, enabling three incoming/outgoing format changes at whole-head granularity. Previous C64/C32 policies, source, binary and timing records are preserved as controls; the new extension is isolated. The artifact provides exact revisions, generated source, policy hashes, validation and reproduction commands.''')
between('\\subsection{Baselines and measurement protocol}','\\input{generated/evaluation_results}',r'''\subsection{Baselines and measurement protocol}
\Cref{tab:baselines} declares each outgoing family. All use identical indexed in-place state and stage inputs. Materialized methods use FP32 operand copies/transposed state; previous Direct constructs canonical BF16 operands. ``Best'' is the minimum process median in its declared family, not a deployed adaptive scheduler. The new policy is excluded from every control envelope.

\begin{table}[t]\centering\small
\caption{Fresh outgoing comparisons. C is chunk length; the selected configuration is frozen before evaluation.}\label{tab:baselines}
\begin{tabular}{@{}p{.30\linewidth}p{.65\linewidth}@{}}\toprule
Name & Declared implementations\\\midrule
Model (ours) & Three format/workspace changes; calibrated C/value-row choice\\
Previous & Original Direct64; C16/32 also in CPU16\\
AMX-Mat & Materialized BF16 AMX, best C16/32/64\\
AVX-BF16 & AMX disabled; previous direct/materialized C16/32/64\\
FP32 / SIMD & FP32 C16/32/64 and fused vector update\\
CPU16 & Best 6 uncapped BF16, 6 capped BF16, 3 FP32 and SIMD controls\\
Generic lean & Same focused scratch; conventional scan/gather; best of all 16 C/value-row choices\\\bottomrule
\end{tabular}\end{table}

Core-controls and Layer-controls each contain the previous C32/SIMD policy, materialized C16/C32/C64 and SIMD, with identical remaining operations. The new complete-core chunk/factorial grid is reported separately. Stress inputs use the ten uncapped controls; capped runs cover trained images. Historical 13-control results retain their original membership and campaign.

New kernel cells use three fresh processes, two warmups and seven randomized windows per configuration. Layer transfer uses three processes, one warmup and three windows. Output/state checks precede timing; resets are excluded. ISA campaigns run sequentially. Cell speedup is the median of three control/candidate process-median ratios; bars show observed process ranges, not confidence intervals. Cross-ISA replicate matching is bookkeeping, not within-process pairing. Geometric means aggregate identical cases. A 1.30$\times$ rate gain equals 23.1\% lower latency.''')
between('\\section{Limitations}','\\section{Conclusion}',r'''\section{Limitations}
We evaluate one server and deterministic images; one dense K3 layer is the largest trained timed unit. GPU parameters remain structural and uncalibrated. CPU calibration covers limited synthetic shapes; oracle regret and prediction failures bound its validity. Configuration-selection overhead is outside the reported kernel boundary. Stronger tuned generic-lean controls reduce average gain and reveal regressions; no global optimality is claimed. Remaining hybrid layers, generated quality and full scheduler execution are unmeasured. BF16 operands approximate the declared equations. Snapshots, speculation and cross-call ownership remain unsupported. Fixed KDA state does not bound MLA history or model weights. Full-model SLO, power/cost and H20 parity require deployment evidence.''')
between('\\section{Conclusion}','\\bibliography{references}',r'''\section{Conclusion}
GPU/CPU models expose different operand, state and task costs. Blocked packing, paired production and focused workspace improve AMX outgoing updates; a calibrated finite-space policy further chooses chunk/value rows. Factorials and oracle regret expose conditional benefits, while complete-layer transfer remains limited. Complete serving validation remains open.''')
if '\\input{optimality_details.source}' not in t:t=t.replace('\\end{document}','\\input{optimality_details.source}\n\\end{document}')
p.write_text(t)
p=root/'research/kda_system/revise_balanced_manuscript.py';t=p.read_text()
line="subprocess.run(['python','research/kda_system/optimality_figures.py'],cwd=root,env=env,check=True)"
if line not in t:t=t.replace("source=root/'paper/main.source.tex'",line+"\nsource=root/'paper/main.source.tex'")
p.write_text(t)
p=root/'research/kda_system/presentation_audit.py';t=p.read_text()
t=t.replace("'fig:scaling','fig:layer']","'fig:scaling']")
t=t.replace("'all six main figure numbers unique'","'all five main figure numbers unique'").replace('len(figure_labels)==6','len(figure_labels)==5')
p.write_text(t)
p=root/'research/kda_system/ARTIFACT_README.md';t=p.read_text()
if '## Model-guided optimization and exhaustive configuration evidence' not in t:t+='''
## Model-guided optimization and exhaustive configuration evidence

The current paper evaluates a separate optimized extension. Read `research/kda_system/OPTIMALITY.md`, `paper/optimality_details.source.tex` and `reports/kda_system/optimality/summary.json`. The original source/binary and primary data are preserved; the old headline counts above describe the historical campaign. New controls include the previous Direct variants and capped BF16 strategies, giving an explicitly declared 16-control trained-image envelope. Calibration precedes evaluation; measured grid minima are evaluation oracles, never deployed choices. Configuration selection is outside the kernel timing boundary.

Build with `python research/kda_system/build_optimality.py`, validate with `optimality_validate.py`, then run `optimality_run.py`, `optimality_supplement_run.py`, `optimality_layer_run.py`, and `optimality_lean_run.py` sequentially inside Docker. `optimality_serving_check.py` checks the optimized core through the installed process-local SGLang wrapper without changing the existing serving container. `optimality_analyze.py` audits and exports every new window/median; `optimality_figures.py` renders plots, macro values and tables. Plans, all 16 chunk/value-row configurations, full mechanism factorials, policy predictions/regret, complete-core/layer records and source hashes are under `reports/kda_system/optimality/`.
'''
p.write_text(t)
print('MODEL-GUIDED OPTIMIZATION INTEGRATED INTO CANONICAL PAPER SOURCES')
