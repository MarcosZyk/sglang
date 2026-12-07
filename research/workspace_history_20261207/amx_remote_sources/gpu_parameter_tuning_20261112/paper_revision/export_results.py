"""Export new direct three-arm comparisons and the frozen tuning envelope."""
from pathlib import Path
import datetime,hashlib,json,statistics
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/gpu_parameter_tuning_20261112";P=O/"paper_revision";G=R/"paper/generated"
a=json.loads((O/"AGGREGATE.json").read_text());assert a["complete"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,h in a["evidence_hashes"].items():assert sha(R/name)==h,name
main=a["primary"];selected=a["selected"]
get=lambda c,n:next(x for x in a["cells"] if x["cores"]==c and x["case"]["name"]==n)
macros={"ParamPrefillMin":(min(x["ratios"]["tuned_to_amx"]["median"] for x in main),2),
 "ParamPrefillMax":(max(x["ratios"]["tuned_to_amx"]["median"] for x in main),2),
 "ParamPrefillGM":(a["GM"]["tuned_to_amx"],2),"ParamLocalTuningGM":(a["GM"]["default_to_tuned"],2),
 "ParamDefaultToAMXGM":(a["GM"]["default_to_amx"],2),"ParamTrainingGM":(selected["training_score"],2),
 "ParamNumericalMax":(100*a["numerical"]["largest_benchmark_normalized_rms"],3)}
for c,label in [(32,"ThirtyTwo"),(64,"SixtyFour"),(96,"NinetySix")]:
    macros["ParamRagged"+label]=(get(c,"M_B4_ragged")["latency_ms"]["amx"],3)
for c,label in [(32,"ThirtyTwo"),(96,"NinetySix")]:
    macros["ParamSingleton"+label]=(get(c,"M_B1")["latency_ms"]["amx"],3)
generated=[]
def save(name,lines):
    f=G/name;f.write_text("\n".join(lines)+"\n");generated.append(f)
save("parameter_results_macros.tex",["% Generated from accepted same-process three-arm comparisons."]+[r"\newcommand{\%s}{%s}"%(name,format(value,f".{digits}f")) for name,(value,digits) in macros.items()])
table=[r"\begin{table}[t]",r"\centering\small",r"\setlength{\tabcolsep}{2.6pt}",
 r"\caption{Complete KDA prefill at 64 cores, H32/D128. All three columns are CPU implementations; values are ms. Gain is the same-process tuned-port/AMX ratio.}",
 r"\label{tab:complete-prefill}",r"\begin{tabular}{@{}lrrrr@{}}",r"\toprule",
 r"Requests / length & Default & Tuned & AMX & Gain\\",r"\midrule"]
labels=["B1 / 326","B1 / 1,286","B1 / 6,843","B4 / equal","B4 / unequal"]
for label,x in zip(labels,main):
    v=x["latency_ms"];table.append(f'{label} & {v["default"]:.3f} & {v["tuned"]:.3f} & {v["amx"]:.3f} & $ {x["ratios"]["tuned_to_amx"]["median"]:.2f}'+r"\times$\\")
table += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
save("parameter_prefill_table.tex",table)
table=[r"\begin{table}[h]",r"\centering\small",r"\setlength{\tabcolsep}{6pt}",
 r"\caption{Complete KDA latency across balanced worker budgets. Default and tuned retain the GPU flow; AMX uses the fixed C32 redesign. Latency is ms; gain compares tuned port with redesign.}",
 r"\label{tab:core-scaling}",r"\begin{tabular}{@{}lrrrrr@{}}",r"\toprule",
 r"Geometry & Cores & Default port & Tuned port & AMX redesign & Gain\\",r"\midrule"]
for name in ["M_B1","M_B4_ragged"]:
    for j,c in enumerate([32,48,64,80,96]):
        x=get(c,name);v=x["latency_ms"];label=("B1 / 1,286" if name=="M_B1" else "B4 / unequal") if j==0 else ""
        table.append(f'{label} & {c} & {v["default"]:.3f} & {v["tuned"]:.3f} & {v["amx"]:.3f} & $ {x["ratios"]["tuned_to_amx"]["median"]:.2f}'+r"\times$\\")
    if name=="M_B1":table.append(r"\midrule")
table+=[r"\bottomrule",r"\end{tabular}",r"\end{table}"];save("parameter_scaling_table.tex",table)
table=[r"\begin{table}[h]",r"\centering\small",r"\setlength{\tabcolsep}{6pt}",
 r"\caption{Parameter-only reference search. The first four dimensions form the 144-configuration grid; padding is refined on seven shortlisted base configurations. All final cases use one frozen parameter tuple.}",
 r"\label{tab:parameter-search}",r"\begin{tabular}{@{}llll@{}}",r"\toprule",
 r"Parameter & Search choices & Source default & Selected\\",r"\midrule",
 r"Chunk length & 16, 32, 64, 128 & 64 & 64\\",
 r"State value tile & 16, 32, 64, 128 & 32 & 64\\",
 r"Output value tile & 32, 64, 128 & 64 & 128\\",
 r"Generic matrix N block & 16, 32, 64 & 64 & 64\\",
 r"Inverse row padding (floats) & 0, 16 (shortlist) & 0 & 16\\",
 r"\bottomrule",r"\end{tabular}",r"\end{table}"]
save("parameter_search_table.tex",table)
worker=json.loads((O/"confirm/worker_c64_r0.json").read_text())
row=next(x for x in worker["rows"] if x["case"]["name"]=="L_B1")
prof=row["profiles"]
table=[r"\begin{table}[h]",r"\centering\small",r"\setlength{\tabcolsep}{9pt}",
 r"\caption{GPU-flow observer stages for B1/6,843 at 64 cores. Values are medians of three observer runs in ms; these are diagnostic stage clocks, separate from complete-operator speedup measurements.}",
 r"\label{tab:gpu-tuning-phases}",r"\begin{tabular}{@{}lrr@{}}",r"\toprule",
 r"Preserved stage & Default port & Tuned port\\",r"\midrule"]
for i,name in enumerate(prof["phase_names"]):
    v=[statistics.median(x["phase_ms"][i] for x in prof["samples"][k]) for k in ["gpu_default","gpu_tuned"]]
    table.append(f"{name} & {v[0]:.3f} & {v[1]:.3f}"+r"\\")
table+=[r"\bottomrule",r"\end{tabular}",r"\end{table}"];save("parameter_gpu_phase_table.tex",table)
receipt={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"source_sha256":sha(Path(__file__)),"aggregate_sha256":sha(O/"AGGREGATE.json"),"profile_record_sha256":sha(O/"confirm/worker_c64_r0.json"),"generated":{str(p.relative_to(R)):sha(p) for p in generated}}
(P/"TABLES.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("PARAMETER BASELINE EXPORTS",len(generated),flush=True)
