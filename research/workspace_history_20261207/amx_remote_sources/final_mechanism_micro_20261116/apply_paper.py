"""Make the evaluation explain operator gains through matched breakdown and final-policy microbenchmarks."""
from micro_common import *
import re
P=R/"paper";V=O/"paper_revision"
a=json.loads((O/"MICRO_SUMMARY.json").read_text());assert a["complete"]
b=json.loads((R/"reports/kda_system/tuned_amx_breakdown_20261116/BREAKDOWN_SUMMARY.json").read_text());assert b["complete"]
archive=json.loads((V/"ARCHIVE.json").read_text());assert archive["complete"]
assert sha(P/"main.pdf")==archive["old_pdf_sha256"]==sha(V/"previous_paper/main.pdf")
assert not (V/"SOURCE_UPDATED.json").exists()
ep=P/"evaluation_results.source.tex";ap=P/"compact_appendix.source.tex";text=ep.read_text();app=ap.read_text()
for f in [ep,ap]:assert sha(f)==archive["files"][f.name]
M=next(c for c in a["cases"] if c["case"]["name"]=="M_B1")
L=next(c for c in a["cases"] if c["case"]["name"]=="L_B1")
m={e["arm"]["name"]:e for e in M["effects"]};l={e["arm"]["name"]:e for e in L["effects"]}
block=r"""\subsection{Microbenchmarks explain register and operand gains}
\label{sec:mechanism-micro}
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{generated/kda_final_mechanism_micro_20261116.pdf}
\caption{Deleting one technique from the final C32 AMX design at 64 cores, H32/D128. Bars are disabled/full latency; the dashed line is the intact design. (a) Mean target-phase time per chunk/head: solving, coefficient construction, and incoming production plus packing. (b) Uninstrumented complete-operator calls. Every arm retains the same chunk, ownership, direct solve, and ordinary support. Error bars span three fresh processes.}
\label{fig:final-mechanism-micro}
\end{figure*}
We isolate the register and operand choices inside the final C32 owner (\cref{fig:final-mechanism-micro}). Each control disables one selected technique while retaining the other two, the same chunk size, memory ownership, direct solving, matrix calls, and shared runtime support. This connects the local costs in \cref{eq:local-cost} to the complete operator measured above. The combined C32 techniques improve the five-geometry operator control by \CacheSelectedChunkTuningGM{}$\times$; the following component controls identify their marginal effects in the selected implementation.

"""
block+=f"""Register residency shortens feedback without changing its arithmetic recurrence. At 1,286 tokens, retaining the current correction row reduces mean solve time from {m['without_row_residency']['disabled_phase_us']:.3f} to {m['without_row_residency']['full_phase_us']:.3f} $\\mu$s per chunk/head, a {m['without_row_residency']['phase_speedup_geomean']:.2f}$\\times$ phase gain. The long-input gain is {l['without_row_residency']['phase_speedup_geomean']:.2f}$\\times$. The 16 KiB correction table serves previous rows from cache, while eight SIMD accumulators keep the current row live through its feedback steps (\\cref{{sec:cache-design}}). Retaining query, key, and decay vectors similarly reduces coefficient construction from {m['without_coefficient_reuse']['disabled_phase_us']:.3f} to {m['without_coefficient_reuse']['full_phase_us']:.3f} $\\mu$s, with a {m['without_coefficient_reuse']['phase_speedup_geomean']:.2f}$\\times$ gain on both lengths. The respective complete-call gains are {m['without_row_residency']['operator_speedup_geomean']:.2f}$\\times$ and {m['without_coefficient_reuse']['operator_speedup_geomean']:.2f}$\\times$ on the shorter input, and {l['without_row_residency']['operator_speedup_geomean']:.2f}$\\times$ and {l['without_coefficient_reuse']['operator_speedup_geomean']:.2f}$\\times$ on the longer input.

Direct BF16 production removes the intermediate FP32 incoming table described in \\cref{{sec:operand-design}}. At C32/D128, this table occupies 32 KiB; producing and then consuming it entails 64 KiB of logical write/read traffic per full chunk/head. We time production and packing together, since the control moves conversion between these two intervals. Their mean time falls from {m['without_direct_BF16']['disabled_phase_us']:.3f} to {m['without_direct_BF16']['full_phase_us']:.3f} $\\mu$s on the shorter input, giving {m['without_direct_BF16']['phase_speedup_geomean']:.2f}$\\times$ and {l['without_direct_BF16']['phase_speedup_geomean']:.2f}$\\times$ phase gains across the two lengths. Complete-call ratios are {m['without_direct_BF16']['operator_speedup_geomean']:.2f}$\\times$ and {l['without_direct_BF16']['operator_speedup_geomean']:.2f}$\\times$: the longer case remains near parity despite faster operand preparation. This difference between phase and operator effects makes the retained interfaces in the execution model visible. The matched breakdown identifies inverse/transform removal as the dominant architectural saving, while these microbenchmarks quantify the register and producer terms within each owner.

"""
start=text.index(r"\subsection{Register and operand organization improve the redesign}")
end=text.index(r"\subsection{Cache layout and chunk size follow different constraints}",start)
text=text[:start]+block+text[end:]
text=text.replace(r"(\cref{fig:cache-tuning}c)",r"(\cref{fig:cache-tuning}b)").replace(r"(\cref{fig:cache-tuning}b). Their correction",r"(\cref{fig:cache-tuning}a). Their correction")
# Make the raw operator breakdown visible beside the explanation; retain the two-length data in the raw artifact.
case=next(c for c in b["cases"] if c["case"]["name"]=="M_B1")
table=r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Matched profile latency for B1/1,286 at 64 cores, H32/D128. Groups sum to one complete call.}
\label{tab:matched-breakdown}
\begin{tabular}{@{}lrr@{}}
\toprule
Group (ms)&Tuned flow (C64)&AMX (C32)\\
\midrule
"""
names={"prepare":"Normalization/gates","correction":"Coefficients/corrections","state_readout":"State/readout","runtime_other":"Remaining runtime"}
for k in b["groups"]:table+=f"{names[k]} & {case['gpu_groups_ms'][k]:.3f} & {case['amx_groups_ms'][k]:.3f} \\\\\n"
table+=f"\\midrule\nComplete profile & {case['gpu_profile_total_ms']:.3f} & {case['amx_profile_total_ms']:.3f} \\\\\n"
table+=r"""\bottomrule
\end{tabular}
\end{table}

"""
anchor="Direct response solving accounts for most of the measured gap"
pos=text.index(anchor);text=text[:pos]+table+text[pos:]
text=text.replace(r"( \cref{fig:flow-breakdown}a)",r"(\cref{fig:flow-breakdown}a)")
text=text.replace(r"(\cref{fig:flow-breakdown}a). We profile",r"(\cref{fig:flow-breakdown}a and \cref{tab:matched-breakdown}). We profile")
text=text.replace("provides the additive timing method and raw phase table.","provides the additive timing method and component microbenchmark protocol.")
# Remove superseded partial phase tables and the old single-process design screen from the manuscript.
hstart=app.index(r"\section{Matched Breakdown Method}")
hpart=app[hstart:];ts=hpart.index(r"\begin{table}[h]");te=hpart.index(r"\end{table}",ts)+len(r"\end{table}")
hpart=hpart[:ts]+hpart[te:];app=app[:hstart]+hpart
fs=app.index(r"\begin{figure}[h]",app.index(r"\subsection{A joint cache and vector model}"))
fe=app.index(r"\end{figure}",fs)+len(r"\end{figure}")
chunk=r"""\begin{figure}[h]
\centering
\includegraphics[width=.47\textwidth]{generated/kda_cache_chunk_search.pdf}
\caption{C16/32/64/128 source-copy chunk screen, normalized to each singleton's C32. Smaller chunks repeat state preparation; larger chunks increase token-pair work.}
\label{fig:cache-chunk-search}
\end{figure}
\begin{figure}[h]
\centering
\includegraphics[width=.72\textwidth]{generated/kda_cache_vector_validation_20261116.pdf}
\caption{Confirmed same-pointer solve microbenchmarks. (a) Median dense latency relative to width128 at the same chunk. (b) Dense/padded ratio at fixed chunk and register-panel width; error bars span three processes. Allocation, normalization, and coefficient construction are outside the phase clock; each call amortizes 64 solves.}
\label{fig:cache-tuning}
\end{figure}"""
app=app[:fs]+chunk+app[fe:]
app=app[:app.index(r"\section{Matched Breakdown Method}")]+r"""
\section{Matched Breakdown Method}
\label{sec:breakdown-method}
The matched diagnosis uses the selected C64 GPU-flow port and C32 AMX binaries; the common-chunk control runs the same AMX implementation at C64. Three fresh processes measure numeric A/A replicas and separately instrumented calls in 21 randomized, balanced windows of four trials. Both studies reset memory and warm up before each timed call; output disposal and profile extraction follow the clock.

The port records eight sequential global stages. AMX records thirteen intervals per worker; we select the latest-finishing worker's entire phase vector and add the remaining call duration. Averaging the two central calls of each median-latency window and then the three process vectors preserves additivity. Preparation comprises normalization/prefix or normalization/gates. Correction construction comprises coefficients, inverse, and $U/Z$ recomputation in the port, versus causal coefficients and direct solving in AMX. State/readout includes state propagation, operand production/packing, and output products/emission. Remaining runtime covers setup, output/scratch initialization, and launch/join/return intervals. Work can move between these groups when the execution graph changes.

All 36 numeric A/A checks meet the 5\% criterion (maximum 4.00\%); all 45 observer checks preserve output and aliased state bitwise, including nonzero memory, tails, strided inputs, and skipped slots. Profile/numeric median ratios range from 0.983 to 1.055. Plans, raw observations, hashes, and restoration receipts are in \nolinkurl{reports/kda_system/tuned_amx_breakdown_20261116/}.

"""
method=r"""
\subsection{Final-policy component microbenchmarks}
Each deletion retains C32/mode7, ownership, direct solving, matrix support, output initialization, and shared runtime fixes. Variants 12, 9, and 5 disable the three selected techniques individually relative to full variant 13; their low five support bits remain fixed. The two trained-input lengths use the same three-process timing protocol.

For each profiled call, target-phase wall times are summed across workers and divided by the actual chunk/head count. We average the two central calls of the median-latency window. Production and packing are timed together because BF16 conversion moves between them. These mean phase costs differ from the complete-call critical-path decomposition above; whole-call ratios use uninstrumented calls.
"""
method+=f"""All {a['AA_checks']} A/A checks pass (maximum {100*a['max_AA_deviation']:.2f}\\%); all {a['observer_bitwise_checks']} observer checks preserve output and state bitwise. Profile/numeric median ratios range from {a['profile_numeric_ratio_range'][0]:.3f} to {a['profile_numeric_ratio_range'][1]:.3f}.\n\n"""
method+=r"""
\begin{table}[h]
\centering\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{rllrrr}
\toprule
Tokens & Disabled technique & Target & Disabled ($\mu$s) & Full ($\mu$s) & Complete gain\\
\midrule
"""
short={"without_row_residency":("Row residency","Solve"),"without_coefficient_reuse":("Coefficient reuse","Coefficients"),"without_direct_BF16":("Direct BF16","Production/pack")}
for c in a["cases"]:
    for e in c["effects"]:
        name,target=short[e["arm"]["name"]]
        method+=f"{c['case']['lengths'][0]:,} & {name} & {target} & {e['disabled_phase_us']:.3f} & {e['full_phase_us']:.3f} & {e['operator_speedup_geomean']:.3f}$\\times$ \\\\\n"
method+=r"""\bottomrule
\end{tabular}
\caption{Mean target-phase latency per actual chunk/head and the direct within-process complete-call ratio (disabled/full). Individual component effects are measured with the other techniques enabled.}
\label{tab:final-mechanism-micro}
\end{table}
"""

method+=r"""

Raw calls, phase vectors, hashes, and restoration receipts are in \nolinkurl{reports/kda_system/final_mechanism_micro_20261116/}; \nolinkurl{research/kda_system/final_mechanism_micro_20261116/run_campaign.sh} reproduces the study.
"""
app+=method
assert text.count(r"\label{tab:matched-breakdown}")==1
assert r"\input{generated/cache_phase_panel}" not in app
assert "kda_cache_tuning.pdf" not in text+app
text=text.replace("Direct response solving accounts for most of the measured gap to the tuned GPU flow","Correction construction accounts for most of the measured gap to the tuned GPU flow")
text=text.replace("The matched breakdown identifies inverse/transform removal as the dominant architectural saving","The matched breakdown identifies correction construction as the dominant architectural saving")
ep.write_text(text);ap.write_text(app)
write(V/"SOURCE_UPDATED.json",{"complete":True,"utc":utc(),"old_pdf_sha256":archive["old_pdf_sha256"],
      "micro_summary_sha256":sha(O/"MICRO_SUMMARY.json"),"matched_summary_sha256":sha(R/"reports/kda_system/tuned_amx_breakdown_20261116/BREAKDOWN_SUMMARY.json"),
      "sources":{str(f.relative_to(R)):sha(f) for f in [ep,ap]},
      "scope":"Main-text raw operator breakdown plus final-C32 component microbenchmarks; replace single-process C64 screen with confirmed controls and remove superseded partial phase table. All frozen raw evidence retained."})
print("EVALUATION REORGANIZED",flush=True)
