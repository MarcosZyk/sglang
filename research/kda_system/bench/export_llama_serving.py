"""Export one P64 L/G/V serving run and its direct transplant parity; Docker only."""
from pathlib import Path
import argparse,csv,hashlib,json,shutil,statistics,tarfile
assert Path("/.dockerenv").exists(),"Use Docker"
a=argparse.ArgumentParser();a.add_argument("--run",required=True);a.add_argument("--dest",required=True);a.add_argument("--code-commit",required=True)
args=a.parse_args();run=Path(args.run);load=run/"load0";dest=Path(args.dest);dest.mkdir(parents=True,exist_ok=True)
P=Path(__file__).resolve().parent.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,data): (dest/name).write_text(json.dumps(data,indent=2)+"\n")
status=json.loads((load/"status.json").read_text());paired=json.loads((load/"paired.json").read_text())
restore=json.loads((run/"isolation/restored.json").read_text())
parity=json.loads((load/"llama_transplant.json").read_text())
functional=json.loads((load/"prefill_functional_workers.json").read_text())
assert status["complete"] and status["llama_transplant_complete"] and status["prefill_functional_complete"]
assert status.get("float_env_policy")=="ftz_daz","Historical unverified floating environment: retain as historical; do not re-export as fair"
traces=[json.loads(x) for x in (load/"model_trace.jsonl").read_text().splitlines()]
for trace in traces:
    if trace["control"]["phase"] not in ("warmup","main"):continue
    assert trace["control"].get("float_env_enabled",True),"FTZ-off controls belong to the diagnostic exporter"
    for side in ("float_env_before","float_env_after"):
        fp=trace[side]
        assert [x[0] for x in fp]==status["cpu_plan"]["worker_cpus"]
        assert all((x[2]&0x8040)==0x8040 and (x[2]&0x6000)==0 and x[1]==1 and x[3]==64 for x in fp)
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
shares=[]
for length in (1024,2048,4096,8192,16384,32768):
    for name in ("G","L","V"):
        samples=[r["metrics"] for r in main if r["job"]["length"]==length and r["variant"]==name]
        shares.append({"length":length,"variant":name,"measured_requests":len(samples),
            "median_all_20_kda_cpp_ms":statistics.median(r["all_kda_cpp_ms"] for r in samples),
            "median_model_ms":statistics.median(r["model_forward_ms"] for r in samples),
            "median_all_kda_cpp_model_pct":statistics.median(100*r["all_kda_cpp_ms"]/r["model_forward_ms"] for r in samples),
            "median_layer1_kernel_layer_pct":statistics.median(100*r["prefill_kernel_ms"]/r["layer1_ms"] for r in samples)})

# Same-request layer profiles and model-saving decomposition, outside clocks.
model_config=Path(status["command"][status["command"].index("--model-path")+1])/"config.json"
layer_indices=[x-1 for x in json.loads(model_config.read_text())["linear_attn_config"]["kda_layers"]]
assert len(layer_indices)==20
trace_index={t["control"]["sample"]:t for t in traces if t["control"]["phase"]=="main"}
for r in main:
    t=trace_index[r["sample"]]
    assert len(t["all_prefill_cpp_ms"])==20
    assert abs(sum(t["all_prefill_cpp_ms"])-t["kda_cpp_ms"])<1e-8
    assert abs(t["kda_cpp_ms"]-r["metrics"]["all_kda_cpp_ms"])<1e-8
profiles=[];spreads=[];decompositions=[];decomposition_rows=[]
lengths=(1024,2048,4096,8192,16384,32768)
for length in lengths:
    for variant in ("G","L","V"):
        selected=[trace_index[r["sample"]] for r in main if r["job"]["length"]==length and r["variant"]==variant]
        assert len(selected)==6
        medians=[]
        for ordinal,layer in enumerate(layer_indices):
            clocks=[t["all_prefill_cpp_ms"][ordinal] for t in selected]
            medians.append(statistics.median(clocks))
            profiles.append({"length":length,"variant":variant,"kda_ordinal":ordinal,"model_layer_index":layer,
                "median_cpp_ms":medians[-1],"min_cpp_ms":min(clocks),"max_cpp_ms":max(clocks),"requests":len(clocks)})
        mean=statistics.mean(medians)
        spreads.append({"length":length,"variant":variant,"max_to_min_layer_median":max(medians)/min(medians),
            "max_to_mean_layer_median":max(medians)/mean,
            "slowest_model_layer":layer_indices[max(range(20),key=lambda i:medians[i])],
            "representative_layer1_cpp_ms":medians[1],
            "mean_layer_cpp_ms":mean,
            "representative_to_mean":medians[1]/mean})
    for baseline in ("G","L"):
        selected=[]
        for pair in status["pairs"]:
            if pair["case"]!=f"p64_l{length}_{baseline}_to_V":continue
            aa,c,ab=[index[arm["samples"][0]] for arm in pair["arms"]]
            mt=[trace_index[r["sample"]] for r in (aa,c,ab)]
            base_model=(aa["metrics"]["model_forward_ms"]+ab["metrics"]["model_forward_ms"])/2
            candidate_model=c["metrics"]["model_forward_ms"]
            base_kda=(mt[0]["kda_cpp_ms"]+mt[2]["kda_cpp_ms"])/2
            candidate_kda=mt[1]["kda_cpp_ms"]
            saved=base_model-candidate_model;kda_saved=base_kda-candidate_kda
            per_layer=[(mt[0]["all_prefill_cpp_ms"][i]+mt[2]["all_prefill_cpp_ms"][i])/2-mt[1]["all_prefill_cpp_ms"][i] for i in range(20)]
            row={"length":length,"baseline":baseline,"round":pair["round"],
                "baseline_model_ms":base_model,"candidate_model_ms":candidate_model,
                "baseline_all_kda_cpp_ms":base_kda,"candidate_all_kda_cpp_ms":candidate_kda,
                "model_saved_ms":saved,"all_kda_cpp_saved_ms":kda_saved,
                "other_model_interval_saved_ms":saved-kda_saved,
                "baseline_other_model_interval_ms":base_model-base_kda,
                "candidate_other_model_interval_ms":candidate_model-candidate_kda,
                "per_kda_saved_ms":per_layer,"actual_model_ratio":base_model/candidate_model,
                "model_ratio_if_other_interval_unchanged":base_model/(base_model-kda_saved),
                "kda_share_of_model_saved_pct":100*kda_saved/saved if saved else None,
                "twenty_times_representative_cpp_saved_ms":20*per_layer[1]}
            decompositions.append(row);selected.append(row)
        assert len(selected)==3
        keys=("model_saved_ms","all_kda_cpp_saved_ms","other_model_interval_saved_ms","actual_model_ratio",
            "model_ratio_if_other_interval_unchanged","kda_share_of_model_saved_pct","twenty_times_representative_cpp_saved_ms")
        representative=sorted(selected,key=lambda r:r["actual_model_ratio"])[len(selected)//2]
        decomposition_rows.append({"length":length,"baseline":baseline,"pairs":3,
            "representative_round":representative["round"],
            **{k:representative[k] for k in keys}})
write("per_layer.json",{"rows":profiles,"spreads":spreads,"model_layer_indices":layer_indices,
    "scope":"20 individually measured C++ KDA cores in the same 108 formal serving requests; no extra requests"})
write("model_decomposition.json",{"rows":decomposition_rows,"pairs":decompositions,
    "aggregation":"Row uses the actual pair with median direct model ratio. Every component in that row comes from that one pair; sums are exact. All three pairs remain available.",
    "other_interval":"model.forward minus sum of 20 KDA C++ bodies; shared model work plus boundary adaptation and surrounding kernel work, not separately attributed",
    "prediction":"Hold baseline other interval fixed and substitute measured candidate KDA time; not a new performance measurement"})

write("component_shares.json",{"rows":shares,
    "scope":"Sum of the 20 measured KDA C++ bodies / same request model.forward; representative layer1 core / whole layer1",
    "remainder":"Includes shared model work, boundary adaptation and surrounding kernel work; not separately attributed to individual stages"})
oldpath=P/"results/prefill_paper_20261222/main.json"
if oldpath.exists():
    old=json.loads(oldpath.read_text());historical=[]
    for r in rows:
        prev=next(x for x in old if x["length"]==r["length"] and x["level"]==r["level"])
        previous_g=prev["baseline_pair_median_ms"];previous_v=prev["candidate_median_ms"]
        historical.append({"length":r["length"],"level":r["level"],
            "previous_G_ms":previous_g,"current_G_ms":r["G_ms"],
            "G_latency_change_pct":100*(r["G_ms"]/previous_g-1),
            "previous_V_ms":previous_v,"current_V_ms":r["V_in_G_pairs_ms"],
            "V_latency_change_pct":100*(r["V_in_G_pairs_ms"]/previous_v-1)})
    write("historical_consistency.json",{"rows":historical,"previous_result_sha256":sha(oldpath),
        "scope":"Same natural-serving P64/B1 setting; independent processes, all paired baseline medians and candidate medians preserved"})

old_llama_path=P/"results/prefill_llama_three_level_20261223/main.json"
if old_llama_path.exists():
    previous=json.loads(old_llama_path.read_text())
    historical_llama=[]
    for r in rows:
        prev=next(x for x in previous if x["length"]==r["length"] and x["level"]==r["level"])
        historical_llama.append({"length":r["length"],"level":r["level"],
            "previous_L_ms":prev["L_ms"],"current_L_ms":r["L_ms"],
            "L_latency_change_pct":100*(r["L_ms"]/prev["L_ms"]-1),
            "previous_L_over_V":prev["L_over_V"],"current_L_over_V":r["L_over_V"]})
    write("historical_llama.json",{"rows":historical_llama,"previous_result_sha256":sha(old_llama_path),
        "scope":"Independent runs; previous L did not have uniform worker FTZ/DAZ. The controlled 4K cause experiment is separate; these differences are not a new on/off causal measurement."})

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
    "float_env_policy":status["float_env_policy"],"float_env_binary_sha256":status["float_env_binary_sha256"],
    "code_commit":args.code_commit,"model_config_sha256":sha(model_config),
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
    "runtime/serving.py","runtime/float_env.py","native/float_env.cpp","bench/run_once.py","bench/verify_llama_transplant.py",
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(12,3.1))
for ax,level in zip(axs,levels):
    rs=[r for r in rows if r["level"]==level];scale=1000 if level=="model" else 1
    for key,label,color in (("L_ms","llama.cpp KDA","#8a71b2"),("G_ms","GPU flow (G)","#5470a3"),("V_ms","AMX native (V)","#c34c48")):
        variant=key.split("_")[0]
        observed=[[x["metrics"][levels[level]] for x in main if x["job"]["length"]==r["length"] and x["variant"]==variant] for r in rs]
        centers=[r[key]/scale for r in rs]
        errorbars=[[max(0,r[key]-min(v))/scale for r,v in zip(rs,observed)],
            [max(0,max(v)-r[key])/scale for r,v in zip(rs,observed)]]
        ax.errorbar([r["length"] for r in rs],centers,yerr=errorbars,
            fmt="o-",capsize=2,label=label,color=color)
    ax.set_xscale("log",base=2);ax.set_xticks([r["length"] for r in rs],[str(r["length"]//1024)+"K" for r in rs])
    ax.set_title(level.capitalize());ax.set_xlabel("Input length")
    ax.set_ylabel("Latency (s)" if level=="model" else "Latency (ms)");ax.grid(alpha=.2)
axs[0].legend(frameon=False,fontsize=8)
fig.suptitle("Kimi-Linear-48B-A3B, common model stack, B=1, 64 physical cores",fontsize=10)
fig.text(.5,.01,"Bars show observed min/max across six measured requests; not confidence intervals",ha="center",fontsize=8)
fig.tight_layout(rect=(0,.04,1,.96))
for ext in ("pdf","svg","png"):
    target=dest/("three_level_latency."+ext)
    fig.savefig(target,dpi=180,bbox_inches="tight")
    if ext=="svg":target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
plt.close(fig)



fig,axs=plt.subplots(2,3,figsize=(11,6))
for ax,length in zip(axs.flat,lengths):
    for variant,label,color in (("L","llama.cpp KDA","#8a71b2"),("G","GPU flow (G)","#5470a3"),("V","AMX native (V)","#c34c48")):
        rs=[r for r in profiles if r["length"]==length and r["variant"]==variant]
        ax.errorbar([r["model_layer_index"] for r in rs],[r["median_cpp_ms"] for r in rs],
            yerr=[[r["median_cpp_ms"]-r["min_cpp_ms"] for r in rs],[r["max_cpp_ms"]-r["median_cpp_ms"] for r in rs]],
            fmt="o-",markersize=2,capsize=1,label=label,color=color)
    ax.set_title(str(length//1024)+"K");ax.set_yscale("log");ax.grid(alpha=.2)
    ax.set_xlabel("Model layer index (zero based)");ax.set_ylabel("KDA C++ latency (ms)")
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,.95))
fig.suptitle("Uniform FTZ/DAZ, B=1, 64 physical cores: all 20 KDA layers",fontsize=11)
fig.text(.5,.01,"Bars show observed min/max across six formal requests per variant and length.",ha="center",fontsize=8)
fig.tight_layout(rect=(0,.04,1,.90))
for ext in ("pdf","svg","png"):
    target=dest/("kda_layer_profile."+ext);fig.savefig(target,dpi=180,bbox_inches="tight")
    if ext=="svg":target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
plt.close(fig)

# All report statistics come from this run; no frozen percentages from an old table.
fmt_range=lambda values,places=2:f"{min(values):.{places}f}–{max(values):.{places}f}"
def ratios(key,level):return [r[key] for r in rows if r["level"]==level]
def max_aa(variant,level):return max(r[variant+"_max_aa_pct"] for r in rows if r["level"]==level)
parity_max=max(abs(r["relative_latency_difference_pct"]) for r in parity["summaries"])
warm_count=len([r for r in raw if r["phase"]=="warmup"])
lines=["# 统一 FTZ/DAZ：固定64物理核 llama.cpp / G / V 三层 prefill 比较","",
    f"六长度实验已完成。Kimi-Linear-48B-A3B-Instruct，B1/H32/D128，1K–32K；一次模型加载，各长度G/V、L/V各3组直接A/C/A，共{len(main)}个正式请求、{warm_count}个预热请求。构建、验证、采样和分析全部在Docker。",
    "", "L为固定b13598/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f的原GGML CPU KDA，G为CPU/AMX上的GPU flow，V为AMX native方案。比较的是同一个SGLang模型栈内替换KDA，不是完整llama.cpp与SGLang引擎的端到端比较。",
    "", "全部实际64个计算worker统一FTZ/DAZ（MXCSR 0x8040）及RNE，逐请求前后核验。设置与审计均在kernel/layer/model时钟外；本次没有off诊断臂。G/V数值二进制不变，L的数学、dtype和head/token任务拆分不变。原环境遗漏及直接因果证据见[FTZ/DAZ诊断](../prefill_float_env_20261223/REPORT_CN.md)。",
    "", "## 三层主结果",
    "", "G/L绝对latency是各直接配对基线平均值的中位数，V是同长度六个V正式请求的中位数；加速比是逐对(A1+A2)/(2C)的中位数。不能用本表绝对中位数相除替代直接比值。两条边各自的V中位数见main.json/main.csv。"]
for level in levels:
    scale=1000 if level=="model" else 1
    unit="秒" if level=="model" else "毫秒"
    lines+=["",f"### {level}（{unit}）","",
        "|长度|G|llama.cpp KDA (L)|V|G/V|L/V|","|---|---:|---:|---:|---:|---:|"]
    for r in (x for x in rows if x["level"]==level):
        lines.append(f'|{r["length"]//1024}K|{r["G_ms"]/scale:.3f}|{r["L_ms"]/scale:.3f}|{r["V_ms"]/scale:.3f}|{r["G_over_V"]:.3f}×|{r["L_over_V"]:.3f}×|')
lines+=["", "kernel是代表layer1 recurrence core的完整C++ body，含Q/K normalization、公共BF16接口所需转换、recurrence、输出/state写回；排除conv、gate/beta、gated norm及投影。layer是完整decoder layer1；model是同步model.forward，含20个KDA层与7个full-attention层。prefill使用自然serving缓存条件；不是客户端TTFT或decode逐调用冷缓存实验。",
    "", "## 移植与数值验证",
    "", "原GGML源码及许可证保持不变，复用持久workspace；原适配器和移植适配器使用同一原GGML共享库、相同输入、FTZ/DAZ、实际绑核与C++计时范围，每长度3组直接A/C/A。独立FP32参考、非零state、不同storage/slot及续算检查通过；不同设计按预定NRMS≤0.02验收。原/移植同输入的输出/state逐元素相等，完整operator和实际worker检查通过，正式请求生成token IDs全部相同。kernel数值检查与token一致性分别记录。",
    "", "|长度|原适配器 ms|移植 ms|配对latency变化|原A/A最大|","|---|---:|---:|---:|---:|"]
for r in parity["summaries"]:
    lines.append(f'|{r["length"]//1024}K|{r["original_ms"]:.3f}|{r["new_ms"]:.3f}|{r["relative_latency_difference_pct"]:+.2f}%|{r["max_aa_pct"]:.2f}%|')
lines+=["",f"最大绝对配对latency变化为{parity_max:.2f}%，六点均通过原定10%的移植性能一致性验收。上述同输入回放独立于自然serving主表，绝对latency不拼接。公共BF16接口转换成本明确计入，不能把它全部归因为AMX/recurrence差异。",
    "", "## layer 与 model 的一致性",
    "", "下面的KDA占比均用同一请求内20次KDA C++时钟之和除以该请求model时间，再取中位数。逐层时钟使用固定C++数组收集，model结束后读取；没有额外模型请求。",
    "", "|长度|G中KDA占model|L中KDA占model|V中KDA占model|","|---|---:|---:|---:|"]
for length in lengths:
    vals=[next(r["median_all_kda_cpp_model_pct"] for r in shares if r["length"]==length and r["variant"]==v) for v in ("G","L","V")]
    lines.append(f'|{length//1024}K|{vals[0]:.2f}%|{vals[1]:.2f}%|{vals[2]:.2f}%|')
lines+=["", "实际20个KDA层与代表layer1的关系：",
    "", "|长度|L最慢/最快层中位数|L代表层/层均值|G代表层/层均值|V代表层/层均值|","|---|---:|---:|---:|---:|"]
for length in lengths:
    sp={v:next(r for r in spreads if r["length"]==length and r["variant"]==v) for v in ("G","L","V")}
    lines.append(f'|{length//1024}K|{sp["L"]["max_to_min_layer_median"]:.3f}|{sp["L"]["representative_to_mean"]:.3f}|{sp["G"]["representative_to_mean"]:.3f}|{sp["V"]["representative_to_mean"]:.3f}|')
lines+=["", "收益分解选择model直接收益居中的那一组实测A/C/A，表内所有组件均来自该组，model节省=KDA节省+剩余区间节省；完整三组保留在model_decomposition.json。不能将各组件分别取中位数后再要求相加。剩余区间包含公共模型工作及kernel边界外的适配/前后处理，没有进一步归因。",
    "", "|长度|对照|model节省 ms|20个KDA节省 ms|剩余区间节省 ms|实测model收益|只替换KDA的估计|","|---|---|---:|---:|---:|---:|---:|"]
for r in decomposition_rows:
    lines.append(f'|{r["length"]//1024}K|{r["baseline"]}/V|{r["model_saved_ms"]:.3f}|{r["all_kda_cpp_saved_ms"]:.3f}|{r["other_model_interval_saved_ms"]:.3f}|{r["actual_model_ratio"]:.3f}×|{r["model_ratio_if_other_interval_unchanged"]:.3f}×|')
lines+=["", "估计固定baseline的剩余区间，只替换本组实测KDA时间，用于核对收益传递；它不是新测量，也不能替代model主表。完整model与代表layer组成不同，包含7个full-attention层及不同公共运算占比，不能要求两级加速比相等或把代表层节省乘20当作整模型节省。",
    "",f"统一环境后L/V的kernel、layer、model直接收益范围分别为{fmt_range(ratios('L_over_V','kernel'),3)}/{fmt_range(ratios('L_over_V','layer'),3)}/{fmt_range(ratios('L_over_V','model'),3)}×；G/V分别为{fmt_range(ratios('G_over_V','kernel'),3)}/{fmt_range(ratios('G_over_V','layer'),3)}/{fmt_range(ratios('G_over_V','model'),3)}×。不能把公共FTZ/DAZ修复计入任何单方设计贡献；三项源码设计局限见[设计说明](../../LLAMA_KDA_DESIGN_CN.md)，没有拆出三项独立收益。",
    "", "## 一致性、波动与环境",
    "",f"两条对照内V中位数的最大差异：kernel {max(r['V_between_contrasts_pct'] for r in consistency if r['level']=='kernel'):.2f}%、layer {max(r['V_between_contrasts_pct'] for r in consistency if r['level']=='layer'):.2f}%、model {max(r['V_between_contrasts_pct'] for r in consistency if r['level']=='model'):.2f}%。",
    "", "|长度|G kernel最大A/A|L kernel最大A/A|G layer最大A/A|L layer最大A/A|G model最大A/A|L model最大A/A|","|---|---:|---:|---:|---:|---:|---:|"]
for length in lengths:
    rr={r["level"]:r for r in rows if r["length"]==length}
    vals=[rr[level][v+"_max_aa_pct"] for level in levels for v in ("G","L")]
    lines.append("|"+str(length//1024)+"K|"+"|".join(f"{v:.2f}%" for v in vals)+"|")
lines+=["", "所有正式样本与预热记录原样保留，无删样本、自动扩测或额外模型加载。图中error bars为各variant六个实际请求的min/max，不是置信区间；三对统计不能支持细小百分比的精确结论。",
    "", "后两个物理40核组各32计算核，worker交错编号，预留计算核全部SMT兄弟；helpers使用support CPUs。L在B1/H32下仍只有32个recurrence head任务，norm/cast外围可用64核。实际worker单核affinity、全部预热/正式请求前后FTZ/DAZ与RNE核验通过；主计时workspace扩容和activation pool miss为零，服务/IPC退出与隔离恢复通过。",
    "", "与历史G/V的独立进程对照仅用于检查setting和变化，详见historical_consistency.json；旧未统一浮点环境的L结果保留历史用途，不能与新主表混拼或用旧总增益归因架构设计。",
    "", "## 结果和复现",
    "", "- main.json/main.csv、paired.json、raw_samples.jsonl：三层latency、直接收益、A/A及全部样本。",
    "- per_layer.json、model_decomposition.json、component_shares.json：实际20层分布和同请求收益分解。",
    "- transplant_validation.json、functional_workers.json、isolation_restored.json：数值/移植/线程/清理验收。",
    "- provenance.json、raw_context.tar.gz、raw_manifest.json：配置、模型/镜像/源码/二进制SHA和原始trace。",
    "- historical_consistency.json、historical_llama.json：与旧独立进程G/V、未统一环境L的变化；不替代本次直接收益或开关因果证据。",
    "- three_level_latency.pdf/svg/png、kda_layer_profile.pdf/svg/png：三层曲线与实际20个KDA层耗时。",
    "",f"配置见config_p64.json，范围见PLAN_CN.md。代码commit {args.code_commit}；G/V原数值二进制未覆盖。全部结果由本次数据生成，源文件和原始记录随archive保留。"]
(dest/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
write("complete.json",{"complete":True,"figures_complete":True,"report_complete":True,
    "model_loads":1,"lengths":[1024,2048,4096,8192,16384,32768],"levels":list(levels),"variants":["L","G","V"],
    "matplotlib_version":matplotlib.__version__,
    "float_env_policy":status["float_env_policy"],"all_workers_verified":True,
    "per_layer_trace_complete":True,"same_request_decomposition_complete":True,
    "scope":"Common SGLang model stack with KDA kernel substitution"})

print("LLAMA_SERVING_EXPORT_COMPLETE",flush=True)
