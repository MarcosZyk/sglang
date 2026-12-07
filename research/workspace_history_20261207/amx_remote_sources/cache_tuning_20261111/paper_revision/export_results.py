"""Export exact accepted results; manuscript prose uses generated macros."""
from pathlib import Path
import json,hashlib
R=Path("/workspace");assert Path("/.dockerenv").exists()
O=R/"reports/kda_system/cache_tuning_20261111";G=R/"paper/generated";P=O/"paper_revision"
a=json.loads((O/"AGGREGATE.json").read_text());assert a["complete"]
main=a["primary"];gm=a["primary_geometric_means"]
rat=lambda key:[x["ratios"][key]["median"] for x in main]
macros={"CachePrefillMin":min(rat("GPU_to_selected")),"CachePrefillMax":max(rat("GPU_to_selected")),"CachePrefillGM":gm["GPU_to_selected"],
 "CacheFixedMin":min(rat("GPU_to_tuned_C64")),"CacheFixedMax":max(rat("GPU_to_tuned_C64")),"CacheFixedGM":gm["GPU_to_tuned_C64"],
 "CacheIncrementalGM":gm["incremental"],"CacheSameChunkGM":gm["same_chunk_tuning"],"CacheSelectedChunkTuningGM":gm["selected_chunk_tuning"],
 "CacheChunkGainGM":gm["chunk_choice"]}
(G/"cache_results_macros.tex").write_text("% Generated from accepted same-process ratios; do not hand-edit.\n"+"\n".join("\\newcommand{\\"+k+"}{"+f"{v:.2f}"+"}" for k,v in macros.items())+"\n")
table=[r"\begin{table}[t]",r"\centering\small",r"\setlength{\tabcolsep}{2.6pt}",
 r"\caption{Complete KDA prefill at 64 cores, H32/D128. The CPU port retains GPU C64; both AMX columns use the tuned row/operand design. Latencies are ms; gain compares the port with selected AMX C32.}",
 r"\label{tab:complete-prefill}",r"\begin{tabular}{@{}lrrrr@{}}",r"\toprule",
 r"Requests / length & Port & AMX C64 & AMX C32 & Gain\\",r"\midrule"]
labels=["B1 / 326","B1 / 1,286","B1 / 6,843","B4 / equal","B4 / unequal"]
for label,x in zip(labels,main):
 v=x["latency_ms"];table.append(f"{label} & {v['GPU_port']:.3f} & {v['tuned_C64']:.3f} & {v['selected_C32']:.3f} & $ {x['ratios']['GPU_to_selected']['median']:.2f}\\times$"+r"\\")
table += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
(G/"cache_prefill_table.tex").write_text("\n".join(table)+"\n")
table=[r"\begin{table}[h]",r"\centering\small",r"\setlength{\tabcolsep}{6pt}",
 r"\caption{Complete-operator latency across balanced worker budgets. Initial C64 is the preserved AMX implementation before cache tuning; the two tuned columns include the selected vector/operand changes. Gain compares initial C64 with selected C32. Values are ms.}",
 r"\label{tab:core-scaling}",r"\begin{tabular}{@{}lrrrrr@{}}",r"\toprule",
 r"Geometry & Cores & Initial C64 & Tuned C64 & Selected C32 & Gain\\",r"\midrule"]
for name in ["M_B1","M_B4_ragged"]:
 for j,x in enumerate(sorted([x for x in a["all_cells"] if x["case"]["name"]==name],key=lambda x:x["cores"])):
  v=x["latency_ms"];label=("B1 / 1,286" if name=="M_B1" else "B4 / unequal") if j==0 else ""
  table.append(f"{label} & {x['cores']} & {v['current_C64']:.3f} & {v['tuned_C64']:.3f} & {v['selected_C32']:.3f} & $ {x['ratios']['incremental']['median']:.2f}\\times$"+r"\\")
 if name=="M_B1":table.append(r"\midrule")
table += [r"\bottomrule",r"\end{tabular}",r"\end{table}"];(G/"cache_scaling_table.tex").write_text("\n".join(table)+"\n")
table=[r"\begin{table}[h]",r"\centering\small",
 r"\caption{Long B1/6,843 critical-worker phase diagnosis. Separate observer builds measure phase wall time; these values are not the uninstrumented speedup denominator. Outside-worker time includes output preparation and call/join work. Values are ms.}",
 r"\label{tab:cache-phases}",r"\begin{tabular}{@{}lrrrr@{}}",r"\toprule",
 r"AMX arm & Coefficients & Solve & Incoming production & Outside worker\\",r"\midrule"]
p=[x for x in a["accepted_profile_summary"] if x["case"]=="L_B1"]
for variant,C,label in [(0,64,"C64 control"),(13,64,"C64 tuned"),(0,32,"C32 control"),(13,32,"C32 tuned")]:
 x=next(x for x in p if x["arm"]["variant"]==variant and x["arm"]["chunk"]==C);ph=x["phase_ms"]
 table.append(f"{label} & {ph['causal coefficients']:.3f} & {ph['triangular solve']:.3f} & {ph['incoming operand production']:.3f} & {x['outside_parallel_ms']:.3f}"+r"\\")
table += [r"\bottomrule",r"\end{tabular}",r"\end{table}"];(G/"cache_phase_table.tex").write_text("\n".join(table)+"\n")
panel=[r"\centering\small",r"\setlength{\tabcolsep}{4pt}",
 r"\captionof{table}{Critical-worker long-input diagnosis (ms). Input: incoming operand production; shared: outside-owner work. Observer timings are separate from speedup measurements.}",
 r"\label{tab:cache-phases}",r"\begin{tabular}{@{}lrrrr@{}}",r"\toprule",
 r"AMX arm & Coeff. & Solve & Input & Shared\\",r"\midrule"]
for variant,C,label in [(0,64,"C64 control"),(13,64,"C64 tuned"),(0,32,"C32 control"),(13,32,"C32 tuned")]:
 x=next(x for x in p if x["arm"]["variant"]==variant and x["arm"]["chunk"]==C);ph=x["phase_ms"]
 panel.append(f"{label} & {ph['causal coefficients']:.3f} & {ph['triangular solve']:.3f} & {ph['incoming operand production']:.3f} & {x['outside_parallel_ms']:.3f}"+r"\\")
panel += [r"\bottomrule",r"\end{tabular}"]
(G/"cache_phase_panel.tex").write_text("\n".join(panel)+"\n")

rec=dict(complete=True,aggregate_sha256=hashlib.sha256((O/"AGGREGATE.json").read_bytes()).hexdigest(),
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),generated={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in G.glob("cache_*.tex")})
(P/"TABLES.json").write_text(json.dumps(rec,indent=2)+"\n");print("CACHE RESULT EXPORTS",len(rec["generated"]),flush=True)
