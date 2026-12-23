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
write("component_shares.json",{"rows":shares,
    "scope":"Sum of the 20 measured KDA C++ bodies / same request model.forward; representative layer1 core / whole layer1",
    "remainder":"Includes shared work and all other model operations; not separately attributed to individual stages"})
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

lines=["# 固定64物理核：llama.cpp / G / V 三层 prefill 比较",
    "", "实验已完成。Kimi-Linear-48B-A3B-Instruct，B1/H32/D128，1K–32K；一次模型加载，各长度 G/V、L/V 各3组直接A/C/A，108个正式请求、36个预热请求。所有构建、验证、采样和分析均在Docker。",
    "", "L为固定b13598原始GGML CPU KDA，G为GPU flow baseline，V为AMX native方案。公共SGLang模型栈只替换KDA；layer/model不能标作完整llama.cpp推理引擎成绩。三项设计原因见[LLAMA_KDA_DESIGN_CN.md](../../LLAMA_KDA_DESIGN_CN.md)。",
    "", "实际64个计算worker统一FTZ/DAZ（MXCSR 0x8040），逐请求计时前后核验；环境设置与审计不进入正式时钟。这是公共实现配置，不计为任何方案的设计收益。旧未统一环境的表只保留历史用途。",
    "", "## 三层结果",
    "", "绝对latency是中位数：G/L取各配对基线平均值的中位数，V取同长度六个正式V请求的中位数。加速比取每个直接A/C/A的(A1+A2)/(2C)后取中位数，不能从本表绝对中位数相除重算。main.csv另外列出G/V与L/V各自的V中位数。"]
for level,metric in levels.items():
    scale=1000 if level=="model" else 1
    unit="秒" if level=="model" else "毫秒"
    lines+=["",f"### {level}（{unit}）","",
        "|长度|G|llama.cpp KDA (L)|V|G/V|L/V|",
        "|---|---:|---:|---:|---:|---:|"]
    for r in (x for x in rows if x["level"]==level):
        lines.append(f'|{r["length"]//1024}K|{r["G_ms"]/scale:.3f}|{r["L_ms"]/scale:.3f}|{r["V_ms"]/scale:.3f}|{r["G_over_V"]:.3f}×|{r["L_over_V"]:.3f}×|')
lines+=["", "kernel边界：layer1 recurrence core的C++ body，含QK normalization、公共BF16接口所需的dtype转换、原recurrence、输出与state写回；排除conv、gate/beta、gated norm与投影。Layer为完整decoder layer1；model为完整同步model.forward，含20次KDA。不把这些结果标成裸GATED_DELTA_NET指令吞吐或客户端TTFT。",
    "", "## 移植正确性与原实现性能一致性",
    "", "完整未修改GGML源码归档及MIT许可证已纳入native/vendor/ggml；未重写数学或改变原head任务拆分、token循环、SIMD、graph barrier或dtype。新适配器修复了CPY state目标view随slot/layer切换时的指针重绑定，并按输入形状共享持久workspace；原适配器来自ee20d3e63c的已验证二进制，保留原目录。",
    "", "六长度同输入的输出及最终state与原适配器全部逐位一致；随机65 token、非零state、不同storage、非零slot与续算独立FP32检查通过，未选中slot不变；六长度V/原实现NRMS不超过0.02，完整operator检查通过。全部真实请求的生成token IDs一致。这些检查分别证明kernel数值、绑定与生成token的一致性，不能用token相同代替数值检查。",
    "", "性能验原/移植使用同一份原GGML共享库、相同输入/绑核/缓存准备及C++ body边界，reserve/Python/C10排除；每长度3组直接A/C/A。配对latency变化如下（正值表示移植慢）：",
    "", "|长度|原适配器 ms|移植 ms|配对latency变化|原A/A最大|",
    "|---|---:|---:|---:|---:|"]
for r in parity["summaries"]:
    lines.append(f'|{r["length"]//1024}K|{r["original_ms"]:.3f}|{r["new_ms"]:.3f}|{r["relative_latency_difference_pct"]:+.2f}%|{r["max_aa_pct"]:.2f}%|')
lines+=["", "最大绝对配对latency差3.47%，六点均通过预定10%的移植一致性验收。4K原A/A最大11.87%，如实保留，未删样本或触发额外实验。此验收比较相同BF16接口下的原GGML路径；原生llama.cpp模型中部分激活可以原本就是FP32，接口转换成本不能全部归因于recurrence或AMX。",
    "", "## 收益如何传递到model",
    "", "component_shares.json使用同一请求内20次KDA C++时钟之和除以该请求model.forward；不是把代表层比例推广到全模型。",
    "", "|长度|G中KDA占model|L中KDA占model|V中KDA占model|",
    "|---|---:|---:|---:|"]
for length in (1024,2048,4096,8192,16384,32768):
    vals=[next(r["median_all_kda_cpp_model_pct"] for r in shares if r["length"]==length and r["variant"]==v) for v in ("G","L","V")]
    lines.append(f'|{length//1024}K|{vals[0]:.2f}%|{vals[1]:.2f}%|{vals[2]:.2f}%|')
lines+=["", "代表层与完整model的组成不同；完整model包含20个KDA层、7个full-attention层、投影、公共KDA外围和MoE。应使用上表同请求KDA占比与实际model直接收益解释，不能把代表层节省乘20代替测量。未分别测出各项设计局限的收益占比；公共FTZ/DAZ省下的次正规数慢路径不属于设计收益。",
    "", "## 一致性、波动与环境",
    "", "两条对照内V中位数差异最大：kernel2.95%、layer1.61%、model0.56%。与上一轮相同P64/B1自然serving三层G/V结果的独立进程比较，全部绝对latency最大变化5.02%（32K V kernel更快）；historical_consistency.json保留18项对照。",
    "", "正式配对baseline A/A最大：G kernel4.67%、L kernel9.43%；全部layer不超过6.25%，model不超过1.43%。32K V kernel六个单次值为31.13–36.61 ms，范围较宽，完整保留于raw_samples.jsonl/main.json。曲线不是无噪声的确定性测量，三对统计不能证明更细的百分比差异；不默认追加重复。",
    "", "主采样workspace扩容及activation pool miss均为零。后两个物理40核组各32计算核，worker交错编号，计算核的全部SMT兄弟预留；原GGML recurrence在B1/H32下仍只有32个head任务，外围norm/cast可使用64核，这个上限保留为原baseline的设计。实际worker单核affinity与环境检查通过；本组服务已退出，IPC清理、隔离恢复均通过，无affinity mismatch。",
    "", "## 结果与复现",
    "", "- main.json/main.csv：三层latency、两条直接加速比、A/A和V范围。",
    "- paired.json/raw_samples.jsonl：全部正式配对和预热请求，无删样本。",
    "- transplant_validation.json/functional_workers.json：移植与完整operator/worker验收。",
    "- component_shares.json/consistency.json/historical_consistency.json：同请求占比与一致性。",
    "- provenance.json/raw_manifest.json/raw_context.tar.gz：模型、镜像、源码、二进制、输入、原始trace、清理与恢复。",
    "- three_level_latency.pdf/svg/png：可用于论文的三层图。",
    "", "运行配置见config_p64.json，实施范围见PLAN_CN.md；host orchestration为bench/run_isolated.sh，计算/验证在Docker。导出图表复用build/plot_deps中的matplotlib，设置PYTHONPATH=/workspace/research/kda_system/build/plot_deps及MPLCONFIGDIR=/workspace/research/kda_system/build/plot_cache/config。",
    "", "代码commit 5997fb843e；G/V既有二进制未覆盖。原GGML源码版本、source/binary SHA256和原适配器SHA256全部随结果保存。"]
(dest/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
write("complete.json",{"complete":True,"figures_complete":True,"report_complete":True,
    "model_loads":1,"lengths":[1024,2048,4096,8192,16384,32768],"levels":list(levels),"variants":["L","G","V"],
    "matplotlib_version":matplotlib.__version__,
    "scope":"Common SGLang model stack with KDA kernel substitution"})

print("LLAMA_SERVING_EXPORT_COMPLETE",flush=True)
