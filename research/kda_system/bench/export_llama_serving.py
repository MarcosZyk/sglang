"""Export one P64 L/G/V serving run and its direct transplant parity; Docker only."""
from pathlib import Path
import argparse,csv,hashlib,json,shutil,statistics,tarfile
assert Path("/.dockerenv").exists(),"Use Docker"
a=argparse.ArgumentParser();a.add_argument("--run",required=True);a.add_argument("--dest",required=True)
args=a.parse_args();run=Path(args.run);load=run/"load0";dest=Path(args.dest);dest.mkdir(parents=True,exist_ok=True)
P=Path(__file__).resolve().parent.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,data): (dest/name).write_text(json.dumps(data,indent=2)+"\n")
status=json.loads((load/"status.json").read_text());paired=json.loads((load/"paired.json").read_text())
restore=json.loads((run/"isolation/restored.json").read_text())
parity=json.loads((load/"llama_transplant.json").read_text())
functional=json.loads((load/"prefill_functional_workers.json").read_text())
assert status["complete"] and status["llama_transplant_complete"] and status["prefill_functional_complete"]
assert restore["complete"] and not restore["errors"] and not restore["affinity_mismatches"]
assert parity["complete"] and parity["numerical_complete"] and functional["complete"]
raw=[json.loads(x) for x in (load/"raw_samples.jsonl").read_text().splitlines()]
main=[r for r in raw if r["phase"]=="main"];index={r["sample"]:r for r in raw}
assert len(main)==108 and len(status["pairs"])==36
assert all(v==0 for r in main for d in r["workspace_delta"] for v in d.values())
levels={"kernel":"prefill_kernel_ms","layer":"layer1_ms","model":"model_forward_ms"}
rows=[];consistency=[]
for length in (1024,2048,4096,8192,16384,32768):
    inputs={r["input_sha256"] for r in raw if r["job"]["length"]==length}
    outputs={r["output_sha256"] for r in raw if r["job"]["length"]==length}
    assert len(inputs)==len(outputs)==1
    for level,metric in levels.items():
        gs=next(r for r in paired["rows"] if r["case"]==f"p64_l{length}_G_to_V" and r["metric"]==metric)
        ls=next(r for r in paired["rows"] if r["case"]==f"p64_l{length}_L_to_V" and r["metric"]==metric)
        values=[r["metrics"][metric] for r in main if r["job"]["length"]==length and r["variant"]=="V"]
        assert len(values)==6
        rows.append({"length":length,"cores":64,"batch":1,"level":level,"G_ms":gs["baseline_ms"],
            "L_ms":ls["baseline_ms"],"V_ms":statistics.median(values),
            "V_in_G_pairs_ms":gs["candidate_ms"],"V_in_L_pairs_ms":ls["candidate_ms"],
            "G_over_V":gs["paired_ratio"],"L_over_V":ls["paired_ratio"],
            "G_median_aa_pct":gs["median_aa_pct"],"G_max_aa_pct":gs["max_aa_pct"],
            "L_median_aa_pct":ls["median_aa_pct"],"L_max_aa_pct":ls["max_aa_pct"],
            "pairs_each":3,"V_min_ms":min(values),"V_max_ms":max(values)})
        diff=100*abs(gs["candidate_ms"]-ls["candidate_ms"])/((gs["candidate_ms"]+ls["candidate_ms"])/2)
        consistency.append({"length":length,"level":level,"V_between_contrasts_pct":diff})
write("main.json",rows)
with (dest/"main.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write("consistency.json",{"rows":consistency,"input_ids_and_output_ids_match_all_variants":True,
    "same_requests_provide_all_three_levels":True,"workspace_growth_main":0,
    "A_A_is_descriptive":True,"no_automatic_reruns":True,
    "V_absolute":"median of all six measured V arms per length; direct ratios use their own pairs"})
for src,target in ((load/"llama_transplant.json","transplant_validation.json"),
    (load/"prefill_functional_workers.json","functional_workers.json"),
    (run/"isolation/restored.json","isolation_restored.json"),
    (load/"paired.json","paired.json"),(load/"raw_samples.jsonl","raw_samples.jsonl")):
    shutil.copyfile(src,dest/target)
write("provenance.json",{"model_revision":status["model_revision"],"image_digest":status["image_digest"],
    "config":status["config"],"source_sha256":status["source_sha256"],
    "native_receipt":status["native_receipt"],"llama_build":status["llama_build"],
    "prefill_flow_binary_sha256":status["prefill_flow_binary_sha256"],
    "prefill_G_binary_sha256":status["prefill_G_binary_sha256"],
    "openmp_library_sha256":status["openmp_library_sha256"],"cpu_plan":status["cpu_plan"],
    "input_provenance":status["input_provenance"],"input_sha256":status["input_sha256"],
    "output_sha256":status["output_sha256"],"command":status["command"],
    "environment":status["environment"],"ipc_cleanup_before":status["ipc_cleanup_before"],
    "ipc_cleanup_after":status["ipc_cleanup_after"],"server_exited":status["server_exited"]})
sources=("native/llama_cpp.cpp","native/build_llama_cpp.py","native/graph.cpp","native/build.py",
    "runtime/serving.py","bench/run_once.py","bench/verify_llama_transplant.py",
    "bench/verify_prefill_paper.py","bench/export_llama_serving.py","bench/openmp_config.py",
    "bench/cpu_plan.py","bench/run_isolated.sh","LLAMA_KDA_DESIGN_CN.md")
archive=dest/"raw_context.tar.gz"
with tarfile.open(archive,"w:gz") as tar:
    tar.add(run,arcname="run")
    for source in sources:
        if (P/source).exists():tar.add(P/source,arcname="source/"+source)
write("raw_manifest.json",{"path":archive.name,"bytes":archive.stat().st_size,"sha256":sha(archive),
    "main_requests":108,"model_loads":1,"direct_serving_pairs":36,
    "transplant_microkernel_samples":len(parity["samples"]),"no_dropped_samples":True})
write("complete.json",{"complete":True,"model_loads":1,"lengths":[1024,2048,4096,8192,16384,32768],
    "levels":list(levels),"variants":["L","G","V"],"scope":"Common SGLang model stack with KDA kernel substitution",
    "kernel_boundary":"C++ body: Q/K norm + dtype adaptation + recurrence + output/state writeback; shared conv/gate/norm excluded"})
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(12,3.1))
for ax,level in zip(axs,levels):
    rs=[r for r in rows if r["level"]==level];scale=1000 if level=="model" else 1
    for key,label,color in (("L_ms","llama.cpp KDA","#8a71b2"),("G_ms","GPU flow (G)","#5470a3"),("V_ms","AMX native (V)","#c34c48")):
        ax.plot([r["length"] for r in rs],[r[key]/scale for r in rs],"o-",label=label,color=color)
    ax.set_xscale("log",base=2);ax.set_xticks([r["length"] for r in rs],[str(r["length"]//1024)+"K" for r in rs])
    ax.set_title(level.capitalize());ax.set_xlabel("Input length")
    ax.set_ylabel("Latency (s)" if level=="model" else "Latency (ms)");ax.grid(alpha=.2)
axs[0].legend(frameon=False,fontsize=8)
fig.suptitle("Kimi-Linear-48B-A3B, common model stack, B=1, 64 physical cores",fontsize=10)
fig.tight_layout()
for ext in ("pdf","svg","png"):fig.savefig(dest/("three_level_latency."+ext),dpi=180,bbox_inches="tight")
plt.close(fig)
print("LLAMA_SERVING_EXPORT_COMPLETE",flush=True)
