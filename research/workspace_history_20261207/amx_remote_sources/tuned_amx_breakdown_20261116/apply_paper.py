"""Insert matched evidence into the paper after preserving the prior published draft."""
from common_breakdown import *
P=R/"paper";V=O/"paper_revision"
summary=json.loads((O/"BREAKDOWN_SUMMARY.json").read_text());assert summary["complete"]
archive=json.loads((V/"ARCHIVE.json").read_text());assert archive["complete"]
assert sha(P/"main.pdf")==archive["old_pdf_sha256"]==sha(V/"previous_paper/main.pdf")
assert not (V/"SOURCE_UPDATED.json").exists()
f=P/"evaluation_results.source.tex";old=f.read_text()
assert sha(f)==archive["files"]["evaluation_results.source.tex"]
M=next(c for c in summary["cases"] if c["case"]["name"]=="M_B1")
L=next(c for c in summary["cases"] if c["case"]["name"]=="L_B1")
section=r"""
\subsection{Breaking down the architectural gain}
\label{sec:flow-breakdown}
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{generated/kda_tuned_amx_breakdown_20261116.pdf}
\caption{Matched breakdown at 64 cores and H32/D128. (a) Additive call-time composition: G is the tuned GPU-flow CPU port (C64); A is AMX redesign (C32). GPU stages execute sequentially; AMX uses one latest-finishing worker's complete phase vector and remaining call time. (b) Numerical clocks hold C64 fixed before changing only the AMX chunk to C32. Values normalize within each process; error bars span three fresh processes.}
\label{fig:flow-breakdown}
\end{figure*}
"""
section+=f"""
Direct response solving accounts for most of the measured gap to the tuned GPU flow (\\cref{{fig:flow-breakdown}}a). We profile the final implementations on the same five geometries, with the same trained inputs, state resets, and balanced 64-core team. The GPU-flow port constructs coefficients, the full inverse, and $U/Z$ tables before advancing memory; the redesigned owner constructs causal coefficients and solves the memory-conditioned correction directly. At 1,286 tokens, this group falls from {M['gpu_groups_ms']['correction']:.3f} to {M['amx_groups_ms']['correction']:.3f} ms, accounting for {100*M['correction_share_of_observed_gap']:.1f}\\% of the observed call-time difference. State propagation and readout fall from {M['gpu_groups_ms']['state_readout']:.3f} to {M['amx_groups_ms']['state_readout']:.3f} ms as the owner shares incoming-memory projection and consumes each local correction and output. At 6,843 tokens, correction construction saves {L['difference_ms']['correction']:.3f} ms, or {100*L['correction_share_of_observed_gap']:.1f}\\% of the net difference.

The composition also exposes the cost of local ownership. On the long singleton, local normalization and gate processing take {L['amx_groups_ms']['prepare']:.3f} ms, compared with {L['gpu_groups_ms']['prepare']:.3f} ms in the port's normalization/prefix stages. The AMX producer normalizes and exponentiates gates within 32 head owners; the GPU-flow normalizers distribute token/head rows over the full 64-worker team and apply gate exponentials in later stages. This organization shifts both work and concurrency across stage boundaries. Output preparation and the remaining runtime contribute {L['gpu_groups_ms']['runtime_other']:.3f} and {L['amx_groups_ms']['runtime_other']:.3f} ms, respectively. The complete profile sums these preparation, correction, state/readout, and remaining-runtime costs.

Holding the chunk at C64 isolates the execution reorganization from the selected chunk size (\\cref{{fig:flow-breakdown}}b). The AMX flow improves uninstrumented complete-call latency by {M['same_C64_flow_speedup_geomean']:.2f}$\\times$ at 1,286 tokens and {L['same_C64_flow_speedup_geomean']:.2f}$\\times$ at 6,843 tokens. Changing only its chunk from C64 to C32 adds {M['C64_to_C32_speedup_geomean']:.2f}$\\times$ and {L['C64_to_C32_speedup_geomean']:.2f}$\\times$, respectively. Thus most of the latency reduction already appears at a common chunk size, supporting the model's distinction between architectural dataflow and local granularity. \\Cref{{sec:breakdown-method}} provides the additive timing method and raw phase table.

"""
anchor=r"\subsection{Register and operand organization improve the redesign}"
assert old.count(anchor)==1
f.write_text(old.replace(anchor,section+anchor))
appendix=P/"compact_appendix.source.tex";original=appendix.read_text()
assert sha(appendix)==archive["files"]["compact_appendix.source.tex"]
method=r"""
\section{Matched Breakdown Method}
\label{sec:breakdown-method}
The matched diagnosis uses the exact selected C64 GPU-flow binary and C32 AMX binary from the primary comparison. Two additional controls run the same AMX implementation at C64 on the longer singletons. Each of three fresh processes measures numeric A/A replicas and separately instrumented calls in randomized, balanced order. Every timed call receives the same full-team state reset and one untimed warmup. Output disposal and profile extraction occur after the call clock.
"""
method+=f"""
The final cohort uses 21 windows with four trials each. All 36 numeric A/A checks meet the fixed 5\\% criterion; the largest deviation is {100*summary['max_numeric_AA_deviation']:.2f}\\%. All {summary['bitwise_observer_checks']} observer checks preserve output and aliased state bitwise, including nonzero initial memory, tails, strided query/key/value inputs, skipped indices, and untouched slots. Observer/numeric median latency ratios range from {summary['observer_profile_numeric_ratio_range'][0]:.3f} to {summary['observer_profile_numeric_ratio_range'][1]:.3f}. The profile clocks describe latency composition; uninstrumented calls provide the same-chunk speedup control.

"""
method+=r"""The reference records eight sequential global stages. The redesigned observer records thirteen intervals inside each worker. For a given call, we select the worker with the latest finish time and use its entire phase vector. Its measured phases plus the remaining whole-call duration form one additive call decomposition. We average the complete vectors from the two central calls in the median-latency window, then average these vectors across three processes. Consequently the phase table sums to the observed call time.

Normalization/prefix stages form the reference's preparation group; diagonal coefficients, inter coefficients/full inverse, and $U/Z$ recomputation form correction construction. State/snapshots and the independent output grid form state/readout. On AMX, normalization/gates form preparation and causal coefficients/direct response solving form correction construction. State/readout includes incoming BF16 production, state packing, the shared prediction/readout product, local output packing/product/emission, and outgoing production/packing/decay/product. Remaining runtime includes call setup, output preparation, scratch/chunk initialization, and the remaining launch/join/return intervals. These groups locate costs in each execution graph; the direct-response and inverse graphs assign some gate and response work to different intervals.

\begin{table}[h]
\centering
\small
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrrrr}
\toprule
&\multicolumn{2}{c}{B1/1,286}&\multicolumn{2}{c}{B1/6,843}\\
Group (ms)&Tuned C64&AMX C32&Tuned C64&AMX C32\\
\midrule
"""
names={"prepare":"Normalization/gates","correction":"Coefficients/corrections","state_readout":"State/readout","runtime_other":"Remaining runtime"}
for k in summary["groups"]:
    method+=f"{names[k]} & {M['gpu_groups_ms'][k]:.3f} & {M['amx_groups_ms'][k]:.3f} & {L['gpu_groups_ms'][k]:.3f} & {L['amx_groups_ms'][k]:.3f} \\\\\n"
method+=f"\\midrule\nComplete profile & {M['gpu_profile_total_ms']:.3f} & {M['amx_profile_total_ms']:.3f} & {L['gpu_profile_total_ms']:.3f} & {L['amx_profile_total_ms']:.3f} \\\\\n"
method+=r"""\bottomrule
\end{tabular}
\caption{Additive matched profile latency. Complete phase vectors retain preparation regressions and remaining interface costs.}
\label{tab:matched-breakdown}
\end{table}

"""
method+=f"""
Source-derived storage volumes corroborate the eliminated interfaces. At C64, the 6,843-token singleton allocates {L['memory']['UZ_MiB']:.0f} MiB for the pair of $U/Z$ tables and {L['memory']['snapshots_MiB']:.0f} MiB for incoming-state snapshots. Writing and reading the snapshots once requires {L['memory']['snapshot_minimum_write_read_MiB']:.0f} MiB of logical traffic. The redesigned C32 owner uses 170.5 KiB of explicit scratch per active worker, independent of sequence length. These values count explicit arrays and interface bytes; the elapsed-time profiles measure the resulting execution.

Plans, all accepted and rejected raw observations, observer records, exact binary hashes, and service-restoration receipts are available in \\nolinkurl{{reports/kda_system/tuned_amx_breakdown_20261116/}}. The measurement driver is \\nolinkurl{{research/kda_system/tuned_amx_breakdown_20261116/run_long.sh}}.

"""
appendix.write_text(original+"\n"+method)
write(V/"SOURCE_UPDATED.json",{"complete":True,"utc":utc(),"old_pdf_sha256":archive["old_pdf_sha256"],
      "summary_sha256":sha(O/"BREAKDOWN_SUMMARY.json"),"figure_sha256":sha(P/"generated/kda_tuned_amx_breakdown_20261116.pdf"),
      "sources":{str(x.relative_to(R)):sha(x) for x in [f,appendix]},
      "scope":"Add compact matched stage breakdown and same-C64 flow control; preserve previous published PDF and all frozen numerical evidence."})
print("PAPER SOURCES UPDATED",flush=True)
