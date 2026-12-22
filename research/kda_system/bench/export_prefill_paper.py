"""Export the authorized prefill paper matrix from shared direct serving pairs. Docker only."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics,tarfile
assert Path("/.dockerenv").exists(),"Use Docker"
p=argparse.ArgumentParser()
p.add_argument("--dest",required=True)
p.add_argument("--p64",required=True);p.add_argument("--p32",required=True)
p.add_argument("--p48",required=True);p.add_argument("--p80",required=True)
p.add_argument("--replay",required=True)
p.add_argument("--no-figures",action="store_true",help="Export tables using only the standard library")
a=p.parse_args();dest=Path(a.dest);dest.mkdir(parents=True,exist_ok=True)
package=Path(__file__).resolve().parent.parent
levels={"kernel":"prefill_kernel_ms","layer":"layer1_ms","model":"model_forward_ms"}
lengths=[1024,2048,4096,8192,16384,32768]
edges=[("G","N"),("N","A"),("A","V"),("G","V")]
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_text())
def lines(x):
    with Path(x).open() as f:
        for row in f:
            if row.strip():yield json.loads(row)
def write(name,data):(dest/name).write_text(json.dumps(data,indent=2)+"\n")
def table(name,rows):
    with (dest/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def environment(run):
    restored=read(run/"isolation/restored.json")
    assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"],restored
    assert not (run/"isolation/session_error.json").exists()
    audits=list(lines(run/"isolation/audits.jsonl"))
    overlap=max(len(r["outside_userspace_overlap"]) for r in audits)
    assert overlap==0,overlap
    return {"restoration_complete":True,"outside_userspace_overlap_max":overlap,
            "audits":len(audits),"restored_sha256":sha(run/"isolation/restored.json")}
def archive(run,name):
    target=dest/name
    with tarfile.open(target,"w:gz") as f:f.add(run,arcname=run.name)
    return {"path":name,"bytes":target.stat().st_size,"sha256":sha(target)}
runs={n:Path(getattr(a,"p"+str(n))) for n in (32,48,64,80)}
data={};allpairs=[];provenance={};archives=[]
for n,run in runs.items():
    root=run/"load0";s=read(root/"status.json");cfg=s["config"]
    assert s["complete"] and s["server_exited"] and not s.get("isolation_failure") and s["prefill_functional_complete"],s
    assert cfg["cores"]==n and cfg["prefill_flow"] and cfg["worker_order"]=="interleaved"
    assert cfg["openmp_runtime"]=="iomp" and cfg["decode_cache_policy"]=="none"
    raw=list(lines(root/"raw_samples.jsonl"));index={r["sample"]:r for r in raw}
    assert len(raw)==len(index)==s["sample_count"]
    assert len([r for r in raw if r["phase"]=="main"])==(216 if n==64 else 9)
    assert len(s["pairs"])==(72 if n==64 else 3)
    functional=read(root/"prefill_functional_workers.json")
    assert functional["complete"] and functional["actual_workers"]==n
    lm={r["control"]["sample"]:r for r in lines(root/"layer_trace.jsonl")}
    mm={r["control"]["sample"]:r for r in lines(root/"model_trace.jsonl")}
    for r in raw:
        assert r["workers"]["threads"]==n and r["workers"]["worker_cpus"]==s["cpu_plan"]["worker_cpus"]
        assert all(c==1 for c in r["workers"]["worker_affinity_counts"])
        assert r["coverage"]=={"extend":1,"decode":0,"batch":1,"input_length":r["job"]["length"],"cached_tokens":0}
        l,m=lm[r["sample"]],mm[r["sample"]]
        assert m["prefill_cpp_calls"]==m["kda_calls"]==20 and l["prefill_node"]==r["variant"]
        assert r["metrics"]["prefill_kernel_ms"]==l["prefill_cpp_kernel_ms"]
        assert r["metrics"]["model_forward_ms"]==m["model_ms"]
        assert 0<l["prefill_cpp_kernel_ms"]<=l["operator_ms"]<=l["layer_ms"]<=m["model_ms"]
        if r["phase"]=="main":assert all(v==0 for g in r["workspace_delta"] for v in g.values())
    assert all(len({r["input_sha256"] for r in raw if r["job"]["length"]==L})==1
               and len({r["output_sha256"] for r in raw if r["job"]["length"]==L})==1
               for L in {r["job"]["length"] for r in raw})
    ps=[]
    for pair in s["pairs"]:
        arms=pair["arms"];assert [r["role"] for r in arms]==["A1","C","A2"]
        samples=[index[r["samples"][0]] for r in arms]
        assert all(len(r["samples"])==1 for r in arms)
        assert len({r["input_sha256"] for r in samples})==len({r["output_sha256"] for r in samples})==1
        for level,metric in levels.items():
            x,y,z=[r["metrics"][metric] for r in samples];base=(x+z)/2
            row={"cores":n,"length":samples[0]["job"]["length"],"level":level,
                 "edge":arms[0]["variant"]+"_to_"+arms[1]["variant"],"round":pair["round"],
                 "baseline":arms[0]["variant"],"candidate":arms[1]["variant"],
                 "baseline_ms":base,"candidate_ms":y,"speedup":base/y,"saved_ms":base-y,
                 "aa_pct":100*abs(z-x)/((x+z)/2),"A1_ms":x,"A2_ms":z,
                 "sample_ids":[r["sample"] for r in samples],"run":run.name}
            ps.append(row)
    data[n]={"raw":raw,"pairs":ps,"status":s};allpairs.extend(ps)
    active_value_workers=sum(r[2]>0 for r in functional["audits"]["V"])
    assert active_value_workers==min(n,64)
    provenance[str(n)]={"config":cfg,"active_value_workers":active_value_workers,"source_sha256":s["source_sha256"],
        "binary_sha256":s["prefill_flow_binary_sha256"],"G_binary_sha256":s["prefill_G_binary_sha256"],
        "openmp_library_sha256":s["openmp_library_sha256"],"image_digest":s["image_digest"],
        "model_revision":s["model_revision"],"input_sha256":s["input_sha256"],
        "output_sha256":s["output_sha256"],"cpu_plan":s["cpu_plan"],
        "functional_sha256":sha(root/"prefill_functional_workers.json"),**environment(run)}
reference=next(r for r in data[64]["raw"] if r["job"]["length"]==16384)
for n in runs:
    assert all(r["input_sha256"]==reference["input_sha256"] and r["output_sha256"]==reference["output_sha256"]
               for r in data[n]["raw"] if r["job"]["length"]==16384)
    assert provenance[str(n)]["model_revision"]==provenance["64"]["model_revision"]
    assert provenance[str(n)]["G_binary_sha256"]==provenance["64"]["G_binary_sha256"]
def summarize(rows):
    assert len(rows)==3
    chosen=sorted(rows,key=lambda r:(r["speedup"],r["round"]))[1]
    return {"cores":chosen["cores"],"length":chosen["length"],"level":chosen["level"],
            "edge":chosen["edge"],"baseline":chosen["baseline"],"candidate":chosen["candidate"],
            "baseline_ms":chosen["baseline_ms"],"candidate_ms":chosen["candidate_ms"],
            "speedup":chosen["speedup"],"saved_ms":chosen["saved_ms"],
            "baseline_pair_median_ms":statistics.median(r["baseline_ms"] for r in rows),
            "candidate_median_ms":statistics.median(r["candidate_ms"] for r in rows),
            "baseline_min_ms":min(r["baseline_ms"] for r in rows),"baseline_max_ms":max(r["baseline_ms"] for r in rows),
            "candidate_min_ms":min(r["candidate_ms"] for r in rows),"candidate_max_ms":max(r["candidate_ms"] for r in rows),
            "aa_median_pct":statistics.median(r["aa_pct"] for r in rows),
            "aa_max_pct":max(r["aa_pct"] for r in rows),
            "speedup_min":min(r["speedup"] for r in rows),"speedup_max":max(r["speedup"] for r in rows),
            "representative_round":chosen["round"],"representative_sample_ids":chosen["sample_ids"],
            "all_pair_sample_ids":[r["sample_ids"] for r in rows],"run":chosen["run"]}
ablation=[summarize([r for r in data[64]["pairs"] if r["length"]==L and
           r["edge"]==x+"_to_"+y and r["level"]==level]) for L in lengths for x,y in edges for level in levels]
main=[r for r in ablation if r["edge"]=="G_to_V"]
scaling=[next(r for r in main if r["length"]==16384 and r["level"]==level) if n==64 else
         summarize([r for r in data[n]["pairs"] if r["level"]==level])
         for n in (32,48,64,80) for level in levels]
# Same requests, secondary mean across all 20 KDA kernels; primary kernel is layer_idx=1.
scaling_all_kda=[]
for n in runs:
    lookup={r["sample"]:r for r in data[n]["raw"]}
    rows=[]
    for pair in [r for r in data[n]["pairs"] if r["length"]==16384 and r["edge"]=="G_to_V" and r["level"]=="model"]:
        x,y,z=[lookup[s]["metrics"]["all_kda_cpp_ms"]/20 for s in pair["sample_ids"]]
        rows.append(dict(pair,level="kernel_mean_20",baseline_ms=(x+z)/2,candidate_ms=y,
                         speedup=(x+z)/(2*y),saved_ms=(x+z)/2-y,
                         aa_pct=100*abs(z-x)/((x+z)/2),A1_ms=x,A2_ms=z))
    scaling_all_kda.append(summarize(rows))
write("core_scaling_mean20.json",scaling_all_kda)
table("core_scaling_mean20.csv",[{k:json.dumps(v,separators=(",",":")) if isinstance(v,list) else v for k,v in r.items()} for r in scaling_all_kda])
assert all(r==next(x for x in ablation if x["length"]==r["length"] and x["edge"]=="G_to_V" and x["level"]==r["level"]) for r in main)
assert all(r==next(x for x in main if x["length"]==16384 and x["level"]==r["level"]) for r in scaling if r["cores"]==64)
checks=[];nodes=[];components=[]
for L in lengths:
    mainraw=[r for r in data[64]["raw"] if r["phase"]=="main" and r["job"]["length"]==L]
    for level,metric in levels.items():
        values={node:statistics.median(r["metrics"][metric] for r in mainraw if r["variant"]==node)
                for node in ("G","N","A","V")}
        nodes.append({"length":L,"cores":64,"level":level,**{node+"_ms":v for node,v in values.items()},
                      "descriptive_G_to_V":values["G"]/values["V"]})
        selected=[r for r in ablation if r["length"]==L and r["level"]==level]
        direct=next(r["speedup"] for r in selected if r["edge"]=="G_to_V")
        product=__import__("math").prod(r["speedup"] for r in selected if r["edge"]!="G_to_V")
        checks.append({"length":L,"level":level,"direct_G_to_V":direct,
                       "product_of_three_separate_pairs":product,"product_vs_direct_pct":100*(product/direct-1),
                       "node_medians_vs_direct_pct":100*((values["G"]/values["V"])/direct-1),
                       "shared_G_to_V_sample_ids":next(r["all_pair_sample_ids"] for r in selected if r["edge"]=="G_to_V"),
                       "main_ablation_shared_exactly":True,"p64_scaling_shared_exactly":L==16384})
    for r in mainraw:
        m=r["metrics"]
        components.append({"length":L,"variant":r["variant"],"sample":r["sample"],
            "first_kernel_ms":m["prefill_kernel_ms"],"first_layer_ms":m["layer1_ms"],
            "model_ms":m["model_forward_ms"],"all_kda_cpp_ms":m["all_kda_cpp_ms"],
            "all_kda_operator_ms":m["all_kda_operator_ms"],
            "first_kernel_layer_pct":100*m["prefill_kernel_ms"]/m["layer1_ms"],
            "all_kda_cpp_model_pct":100*m["all_kda_cpp_ms"]/m["model_forward_ms"],
            "all_kda_operator_model_pct":100*m["all_kda_operator_ms"]/m["model_forward_ms"]})
savings=[]
for L in lengths:
    for pair in [r for r in data[64]["pairs"] if r["length"]==L and r["edge"]=="G_to_V" and r["level"]=="model"]:
        lookup={r["sample"]:r["metrics"] for r in data[64]["raw"]}
        x,y,z=[lookup[s] for s in pair["sample_ids"]]
        diff=lambda k:(x[k]+z[k])/2-y[k]
        model=diff("model_forward_ms");operator=diff("all_kda_operator_ms")
        savings.append({"length":L,"round":pair["round"],"sample_ids":pair["sample_ids"],
            "model_saved_ms":model,"all_kda_operator_saved_ms":operator,
            "all_kda_cpp_saved_ms":diff("all_kda_cpp_ms"),
            "other_model_work_delta_ms":model-operator,
            "other_model_work_delta_pct_of_G_model":100*(model-operator)/((x["model_forward_ms"]+z["model_forward_ms"])/2),
            "layer_saved_ms":diff("layer1_ms"),"first_kernel_saved_ms":diff("prefill_kernel_ms"),
            "first_operator_saved_ms":diff("prefill_operator_ms"),
            "other_layer_work_delta_ms":diff("layer1_ms")-diff("prefill_operator_ms"),
            "observed_model_speedup":pair["speedup"],
            "predicted_model_speedup_from_all_kda_operator":((x["model_forward_ms"]+z["model_forward_ms"])/2)/(((x["model_forward_ms"]+z["model_forward_ms"])/2)-operator),
            "predicted_model_speedup_from_all_kda_cpp":((x["model_forward_ms"]+z["model_forward_ms"])/2)/(((x["model_forward_ms"]+z["model_forward_ms"])/2)-diff("all_kda_cpp_ms"))})
write("savings_consistency.json",savings)
table("savings_consistency.csv",[{**r,"sample_ids":json.dumps(r["sample_ids"])} for r in savings])
replay=Path(a.replay)
assert read(replay/"complete.json")["complete"]
environment(replay)
old=read(package/"results/prefill_full_ablation_20261222/l16384/summary.json")
old=next(r for r in old if r["module"]=="G_to_V")
new=next(r for r in read(replay/"l16384/summary.json") if r["module"]=="G_to_V")
compat={"historical_replay":old,"new_same_context_replay":new,
    "replay_G_change_pct":100*(new["baseline_ms"]/old["baseline_ms"]-1),
    "replay_V_change_pct":100*(new["candidate_ms"]/old["candidate_ms"]-1),
    "replay_speedup_change_pct":100*(new["paired_speedup"]/old["paired_speedup"]-1),
    "current_serving_16k_kernel":next(r for r in main if r["length"]==16384 and r["level"]=="kernel"),
    "note":"Historical/new replay use original frozen input and original binaries. Serving uses the same kernel clock in actual model execution; contexts are kept separate."}
for name,rows in (("main",main),("ablation",ablation),("core_scaling",scaling),("node_medians",nodes),
                  ("pairs",allpairs),("components",components),("consistency",checks)):
    write(name+".json",rows)
    table(name+".csv",[{k:json.dumps(v,separators=(",",":")) if isinstance(v,list) else v for k,v in r.items()} for r in rows])
previous=read(package/"results/prefill_full_ablation_20261222/representative_pairs.json")
compat["historical_representative"]=next(r for r in previous if r["length"]==16384 and r["module"]=="G_to_V")
compat["new_replay_representative"]=sorted(read(replay/"l16384/pairs.json"),key=lambda r:r["speedup"])[1]
write("historical_compatibility.json",compat)
history=[]
for current in [r for r in main if r["level"]=="kernel"]:
    prior=next(r for r in previous if r["length"]==current["length"] and r["module"]=="G_to_V")
    history.append({"length":current["length"],"historical_replay":prior,"current_serving":current,
        "G_change_pct":100*(current["baseline_ms"]/prior["baseline_ms"]-1),
        "V_change_pct":100*(current["candidate_ms"]/prior["candidate_ms"]-1),
        "speedup_change_pct":100*(current["speedup"]/prior["speedup"]-1),
        "different_measurement_contexts":True})
write("historical_context_by_length.json",history)
write("provenance.json",{"cores":provenance,"build":read(dest/"build_provenance.json"),
    "exporter_sha256":sha(Path(__file__)),"raw_samples_preserved":True,
    "primary_clocks":levels,"layer_scope":"Complete KimiDecoderLayer at layer_idx=1",
    "model_scope":"KimiLinearForCausalLM.forward; 20 KDA calls, normal dense/attention/MoE work",
    "latency_selection":"Representative actual pair with median paired ratio, separately per edge/level",
    "speedup_formula":"median of 3 direct A/C/A ratios: (A1+A2)/(2*C)",
    "independent_node_medians":"Descriptive only, not used as direct paired speedups",
    "value_active_workers":{"32":32,"48":48,"64":64,"80":64}})
for n,run in runs.items():archives.append(archive(run,"raw_p"+str(n)+".tar.gz"))
archives.append(archive(replay,"raw_replay_control.tar.gz"))
write("raw_manifest.json",{"archives":archives})
completion={"complete":True,"main_rows":len(main),"ablation_rows":len(ablation),
    "scaling_rows":len(scaling),"main_serving_requests":243,"serving_model_loads":4,
    "replay_performance_calls":9,"main_ablation_GV_exactly_shared":True,"p64_16k_exactly_shared":True,
    "no_automatic_reruns":True,"all_raw_preserved":True}
print("PREFILL_PAPER_EXPORT_COMPLETE",len(main),len(ablation),len(scaling),flush=True)
if a.no_figures:
    write("complete.json",dict(completion,figures_complete=False))
    raise SystemExit(0)
# Static paper figures use exactly the exported paired rows.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"svg.fonttype":"none"})
def savefig(fig,name):
    fig.tight_layout()
    for ext in ("pdf","svg","png"):
        target=dest/(name+"."+ext);fig.savefig(target,dpi=200,bbox_inches="tight")
        if ext=="svg":target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,3.1))
for ax,level in zip(axs,levels):
    rs=[r for r in main if r["level"]==level]
    scale=1000 if level=="model" else 1
    for key,label,color in (("baseline_ms","G","#5470a3"),("candidate_ms","V","#c34c48")):
        ax.plot([r["length"] for r in rs],[r[key]/scale for r in rs],"o-",label=label,color=color)
    ax.set_xscale("log",base=2);ax.set_xticks(lengths,[str(L//1024)+"K" for L in lengths])
    ax.set_title(level.capitalize());ax.set_xlabel("Input length")
    ax.set_ylabel("Latency (s)" if level=="model" else "Latency (ms)");ax.grid(alpha=.2)
axs[0].legend(frameon=False)
savefig(fig,"main_latency")
fig,ax=plt.subplots(figsize=(6.6,3.5))
for edge,color,marker in (("G_to_N","#5470a3","o"),("N_to_A","#8a71b2","s"),
                           ("A_to_V","#c69239","^"),("G_to_V","#c34c48","D")):
    rs=[r for r in ablation if r["level"]=="kernel" and r["edge"]==edge]
    ax.plot([r["length"] for r in rs],[r["speedup"] for r in rs],marker+"-",
            label=edge.replace("_to_"," → "),color=color)
ax.set_xscale("log",base=2);ax.set_xticks(lengths,[str(L//1024)+"K" for L in lengths])
ax.set_xlabel("Input length");ax.set_ylabel("Direct paired kernel speedup")
ax.axhline(1,color="gray",lw=.6);ax.grid(alpha=.2);ax.legend(frameon=False,ncol=2)
savefig(fig,"ablation_speedup")
fig,axs=plt.subplots(1,3,figsize=(12,3.1))
for ax,level in zip(axs,levels):
    rs=[r for r in scaling if r["level"]==level]
    scale=1000 if level=="model" else 1
    for key,label,color in (("baseline_ms","G","#5470a3"),("candidate_ms","V","#c34c48")):
        kind="baseline" if key=="baseline_ms" else "candidate"
        ax.errorbar([r["cores"] for r in rs],[r[key]/scale for r in rs],
            yerr=[[(r[key]-r[kind+"_min_ms"])/scale for r in rs],[(r[kind+"_max_ms"]-r[key])/scale for r in rs]],
            fmt="o-",capsize=3,label=label,color=color)
    ax.set_xticks([32,48,64,80]);ax.set_title(level.capitalize());ax.set_xlabel("Physical core budget")
    ax.set_ylabel("Latency (s)" if level=="model" else "Latency (ms)");ax.grid(alpha=.2)
axs[0].legend(frameon=False)
fig.suptitle("16K, B=1; V active value workers = 32 / 48 / 64 / 64; bars = observed min/max",y=1.04,fontsize=10)
savefig(fig,"core_scaling_latency")
write("complete.json",dict(completion,figures_complete=True))
print("PREFILL_PAPER_FIGURES_COMPLETE",flush=True)
