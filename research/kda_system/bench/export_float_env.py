"""Export the single-point floating-environment cause diagnosis; Docker only."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics,tarfile,shutil
assert Path("/.dockerenv").exists(),"Use Docker"
ap=argparse.ArgumentParser();ap.add_argument("--model-run",required=True);ap.add_argument("--subnormal-run",required=True)
ap.add_argument("--dest",required=True);a=ap.parse_args()
P=Path(__file__).resolve().parent.parent;dest=Path(a.dest);dest.mkdir(parents=True,exist_ok=True)
model=Path(a.model_run);sub=Path(a.subnormal_run);load=model/"load0"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(name,value):(dest/name).write_text(json.dumps(value,indent=2)+"\n")
status=read(load/"status.json");pairing=read(load/"paired.json")
assert status["complete"] and status["prefill_functional_complete"] and not status.get("isolation_failure")
for root in (model,sub):
    receipt=read(root/"isolation/restored.json")
    assert receipt["complete"] and not receipt["errors"] and not receipt["affinity_mismatches"]
raw=[json.loads(x) for x in (load/"raw_samples.jsonl").read_text().splitlines()]
traces=[json.loads(x) for x in (load/"model_trace.jsonl").read_text().splitlines()]
index={r["sample"]:r for r in raw};clock={r["control"]["sample"]:r for r in traces}
main=[r for r in raw if r["phase"]=="main"]
assert len(main)==45 and len(status["pairs"])==15
assert all(v==0 for r in main for delta in r["workspace_delta"] for v in delta.values())
for r in traces:
    if r["control"]["phase"] not in ("warmup","main"):continue
    enabled=r["control"].get("float_env_enabled",True);expected=0x8040 if enabled else 0
    for side in ("float_env_before","float_env_after"):
        assert [x[0] for x in r[side]]==status["cpu_plan"]["worker_cpus"]
        assert all((x[2]&0x8040)==expected and (x[2]&0x6000)==0 and x[1]==1 and x[3]==64 for x in r[side])
    assert len(r["all_prefill_cpp_ms"])==20 and abs(sum(r["all_prefill_cpp_ms"])-r["kda_cpp_ms"])<1e-8
config=read(Path(status["command"][status["command"].index("--model-path")+1])/"config.json")
layers=[x-1 for x in config["linear_attn_config"]["kda_layers"]]
layer_rows=[]
for variant in ("L0","L1","G0","G1","V0","V1"):
    selected=[clock[r["sample"]] for r in main if r["variant"]==variant]
    for i,layer in enumerate(layers):
        vals=[r["all_prefill_cpp_ms"][i] for r in selected]
        layer_rows.append({"variant":variant,"kda_ordinal":i,"model_layer_index":layer,
            "median_cpp_ms":statistics.median(vals),"min_cpp_ms":min(vals),"max_cpp_ms":max(vals),
            "requests":len(vals)})
write("per_layer.json",layer_rows)
mechanism=[]
for pair in status["pairs"]:
    if pair["case"]!="p64_l4096_L0_to_L1":continue
    rows=[index[arm["samples"][0]] for arm in pair["arms"]]
    a1,c,a2=rows;tt=[clock[r["sample"]] for r in rows]
    delta=[(tt[0]["all_prefill_cpp_ms"][i]+tt[2]["all_prefill_cpp_ms"][i])/2-tt[1]["all_prefill_cpp_ms"][i] for i in range(20)]
    total=sum(delta);saved=(a1["metrics"]["model_forward_ms"]+a2["metrics"]["model_forward_ms"])/2-c["metrics"]["model_forward_ms"]
    mechanism.append({"round":pair["round"],"model_saved_ms":saved,"all_kda_saved_ms":total,
        "other_model_saved_ms":saved-total,"per_kda_saved_ms":delta,"top3_ordinals":[0,17,18],
        "top3_model_layer_indices":[layers[i] for i in (0,17,18)],
        "top3_saved_ms":sum(delta[i] for i in (0,17,18)),
        "top3_share_of_kda_saved_pct":100*sum(delta[i] for i in (0,17,18))/total})
write("mechanism.json",{"pairs":mechanism,"all_samples_preserved":True,
    "median_model_saved_ms":statistics.median(r["model_saved_ms"] for r in mechanism),
    "median_all_kda_saved_ms":statistics.median(r["all_kda_saved_ms"] for r in mechanism),
    "median_other_model_saved_ms":statistics.median(r["other_model_saved_ms"] for r in mechanism),
    "median_top3_saved_ms":statistics.median(r["top3_saved_ms"] for r in mechanism),
    "median_top3_share_of_kda_saved_pct":statistics.median(r["top3_share_of_kda_saved_pct"] for r in mechanism)})
metrics={"kernel":"prefill_kernel_ms","layer":"layer1_ms","model":"model_forward_ms"}
table=[]
for level,metric in metrics.items():
    g=next(r for r in pairing["rows"] if r["case"]=="p64_l4096_G1_to_V1" and r["metric"]==metric)
    l=next(r for r in pairing["rows"] if r["case"]=="p64_l4096_L1_to_V1" and r["metric"]==metric)
    vs=[r["metrics"][metric] for r in main if r["variant"]=="V1" and r["case"] in ("p64_l4096_G1_to_V1","p64_l4096_L1_to_V1")]
    table.append({"level":level,"G_ms":g["baseline_ms"],"L_ms":l["baseline_ms"],"V_ms":statistics.median(vs),
        "V_in_G_pairs_ms":g["candidate_ms"],"V_in_L_pairs_ms":l["candidate_ms"],
        "G_over_V":g["paired_ratio"],"L_over_V":l["paired_ratio"],
        "G_max_aa_pct":g["max_aa_pct"],"L_max_aa_pct":l["max_aa_pct"]})
write("fair_4k.json",table)
controls=[r for r in pairing["rows"] if any(r["case"].endswith(x) for x in ("L0_to_L1","G0_to_G1","V0_to_V1")) and r["metric"] in (*metrics.values(),"all_kda_cpp_ms")]
write("controls.json",controls)
plain=read(sub/"results/reference.json");diag=read(sub/"results/instrumented.json")
assert plain["complete"] and diag["complete"]
assert all(e["bitwise"] and e["finite"] for r in diag["rows"] for e in r["bitwise_vs_uninstrumented"])
assert all(e["bitwise"] and e["finite"] for r in diag["checks"] for e in r["errors"])
write("subnormal_counts.json",diag);write("same_input_replay.json",plain)
write("source_patch.json",read(sub/"results/source_patch.json"))
captures=[{"path":str(p),"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted((load/"float_captures").glob("*.pt"))]
write("capture_manifest.json",{"captures":captures,"stored_in_ignored_remote_build":True,
    "regeneration":"Same model/input/control/sources, capture ordinal0 and ordinal1 during the second L0 warm request"})
for src,target in ((load/"paired.json","paired.json"),(load/"raw_samples.jsonl","raw_samples.jsonl"),
    (load/"prefill_functional_workers.json","functional_workers.json"),
    (model/"isolation/restored.json","model_isolation_restored.json"),
    (sub/"isolation/restored.json","subnormal_isolation_restored.json")):
    shutil.copyfile(src,dest/target)
write("provenance.json",{"config":status["config"],"source_sha256":status["source_sha256"],
    "model_revision":status["model_revision"],"image_digest":status["image_digest"],
    "cpu_plan":status["cpu_plan"],"native_receipt":status["native_receipt"],
    "float_env_binary_sha256":status["float_env_binary_sha256"],"float_env_policy":status["float_env_policy"],
    "llama_build":status["llama_build"],"prefill_flow_binary_sha256":status["prefill_flow_binary_sha256"],
    "command":status["command"],"environment":status["environment"],"model_config_sha256":sha(Path(status["command"][status["command"].index("--model-path")+1])/"config.json"),
    "kda_model_layer_indices":layers,"ipc_cleanup_before":status["ipc_cleanup_before"],"ipc_cleanup_after":status["ipc_cleanup_after"],
    "input_sha256":status["input_sha256"],"output_sha256":status["output_sha256"]})
archive=dest/"raw_context.tar.gz"
with tarfile.open(archive,"w:gz") as tar:
    def small(info):return None if info.name.endswith(".pt") else info
    tar.add(model,arcname="model_run",filter=small);tar.add(sub,arcname="subnormal_run",filter=small)
    for source in ("native/float_env.cpp","native/graph.cpp","native/build.py","native/llama_cpp.cpp",
        "runtime/float_env.py","runtime/serving.py","bench/run_once.py","bench/diagnose_subnormal.py",
        "bench/verify_prefill_paper.py","bench/verify_llama_transplant.py","bench/export_float_env.py"):
        tar.add(P/source,arcname="source/"+source)
write("raw_manifest.json",{"path":archive.name,"sha256":sha(archive),"bytes":archive.stat().st_size,
    "model_loads":1,"main_model_requests":45,"model_pairs":15,"same_input_replay_samples":len(plain["samples"]),
    "instrumented_performance_samples":0,"no_dropped_samples":True,"tensor_payloads_excluded":True})
m=read(dest/"mechanism.json")
md=["# llama.cpp KDA 的 FTZ/DAZ 不一致诊断","",
    "结论：旧test stack只给G/V的数值worker加了FTZ/DAZ保护，L沿用ambient环境，造成少数KDA层出现次正规数慢路径。代表layer1未出现这种严重情况，所以旧layer收益低估了L在全model中的额外开销。这个公共实现遗漏不能算成AMX设计收益。",
    "", "仅固定P64/B1/L4096，一次模型加载、5条必要边各3组直接A/C/A，45个正式请求；随后仅回放同请求的首层与代表层输入。全部执行、构建和分析在Docker，未重跑六长度矩阵。",
    "", "## 直接证据","",
    "|KDA ordinal（0-based）|实际model layer index|ambient off中位 ms|FTZ/DAZ on中位 ms|",
    "|---|---:|---:|---:|"]
for ordinal in (0,1,17,18):
    v=[next(r["median_cpp_ms"] for r in layer_rows if r["variant"]==name and r["kda_ordinal"]==ordinal) for name in ("L0","L1")]
    md.append(f"|{ordinal}|{layers[ordinal]}|{v[0]:.3f}|{v[1]:.3f}|")
md+=["", f"直接配对的model时延节省中位数为{m['median_model_saved_ms']:.3f} ms，20次KDA合计节省{m['median_all_kda_saved_ms']:.3f} ms，其他model区间仅变化{m['median_other_model_saved_ms']:.3f} ms。ordinal0/17/18三层贡献KDA节省的{m['median_top3_share_of_kda_saved_pct']:.2f}%，是旧model/代表layer差异的主因。",
    "", "## 原recurrence中的次正规值计数","",
    "诊断版保留原浮点运算和调度，只在独立ignored源码树内加入整数位分类；其输出/state与未加计数的原实现按相同模式逐元素相等（torch.equal）。带计数的latency不进入任何性能表。",
    "", "|捕获层|FTZ/DAZ|Q/K/V/g次正规观测|state衰减后次正规观测|update后state|输出|",
    "|---|---|---:|---:|---:|---:|"]
for r in diag["rows"]:
    t=r["totals"];md.append(f'|{r["ordinal"]}|{"on" if r["ftz_daz"] else "off"}|{sum(t[k] for k in ("q_sub","k_sub","v_sub","g_sub"))}|{t["state_decay_sub"]}|{t["state_update_sub"]}|{t["output_sub"]}|')
md+=["", "首层off有2,810,098次衰减后state元素观测为FP32次正规值：head13占2,810,045次，head10占53次；第2个token起出现。head13的MXCSR从0x1fa0变为0x1fb2，DE与UE状态位置位，佐证该worker消费了次正规数并发生underflow。这些是累计元素观测和sticky状态位，不是独立元素数或硬件assist计数。它发生在state×exp(g)之后、state×k点积之前，后续rank update又恢复正常值。因此只查原始输入、最终state或输出会漏掉。",
    "", "同输入原kernel回放（无计数，3组直接A/C/A）：","",
    "|捕获层|off ms|on ms|直接开关收益|",
    "|---|---:|---:|---:|"]
for r in plain["rows"]:md.append(f'|{r["ordinal"]}|{r["off_ms"]:.3f}|{r["on_ms"]:.3f}|{r["speedup"]:.3f}×|')
md+=["", "两个捕获层开关前后的最终输出/state也逐元素相等；诊断文件中的bitwise字段是torch.equal数值相等检查。FTZ把衰减后极小的结果归零，DAZ使次正规操作数按零消费；本次同时切换两位，没有分别测两者贡献，也没有硬件assist计数，不能把上述元素观测称作assist数。",
    "", "## 统一环境后的公平4K三层结果","",
    "|Level|G ms|L ms|V ms|G/V|L/V|","|---|---:|---:|---:|---:|---:|"]
for r in table:md.append(f'|{r["level"]}|{r["G_ms"]:.3f}|{r["L_ms"]:.3f}|{r["V_ms"]:.3f}|{r["G_over_V"]:.3f}×|{r["L_over_V"]:.3f}×|')
md+=["", "绝对latency是各端点中位数，V使用两个公平对照内六个正式请求；加速比来自各自的直接(A1+A2)/(2C)，不能直接拿绝对中位数相除。kernel只指layer1 recurrence的C++ body；layer是完整decoder layer1，model是包含20个KDA和7个full-attention层的同步完整forward。",
    "", "开关对照如下；G0/V0仅表示ambient off，它们recurrence内部的原FTZ保护仍然开启，所以这些边主要检查公共model工作是否因环境变动而改变。",
    "", "|边|指标|基线 ms|候选 ms|直接收益|最大A/A|","|---|---|---:|---:|---:|---:|"]
for r in controls:md.append(f'|{r["baseline"]}→{r["candidate"]}|{r["metric"]}|{r["baseline_ms"]:.3f}|{r["candidate_ms"]:.3f}|{r["paired_ratio"]:.3f}×|{r["max_aa_pct"]:.2f}%|')
md+=["", "本次公平L/V对照的kernel/layer最大A/A为15.55%/10.33%，model最大0.73%；全部样本保留，不自动扩测，不把单点的百分比末位当作精确结论。\n\n统一后L各KDA层耗时接近，model收益低于代表layer收益是正常的组成差异：完整model还包含投影、MoE、公共KDA外围以及7个full-attention层，它们在两种计时范围中的占比不同。不能要求layer/model加速比相等，也不能用单层节省乘20代替实际整model测量。",
    "", "## 公共修复与论文使用范围","",
    "native/float_env.cpp在实际OpenMP worker上设置MXCSR FTZ/DAZ；runtime/float_env.py在model计时前设置、计时后审计。所有45个正式请求及预热的64-worker前后都符合所选模式、单核affinity和RNE舍入模式；主计时workspace扩容/pool miss为零。G/L/V同用公共控制，原GGML数学、dtype、调度和既有G/V二进制不变。关闭仅用于明确标记的诊断。",
    "", "只调用torch.set_flush_denormal(True)不足以证明所有worker一致。20层时钟存固定C++数组，计时结束后读取；环境控制、审计和诊断scan都排除在正式kernel/layer/model时钟之外。公共FTZ/DAZ、workspace、线程环境及输入协议统一属于实现底线，不能作为单方优化贡献。",
    "", "旧20261223六长度L/G/V表保留历史数值，其L model收益受到FTZ/DAZ不一致污染，不能作为架构设计的最终论文证据。当前只验证了公平4K点；其余五点需要按统一环境重新采样，未在本任务中自动重跑或推算。",
    "", "所有生成token IDs一致；独立捕获kernel数值检查与token检查分别保存。原/诊断库数值相等、全部workspace/实际绑核、两次隔离清理恢复均通过。上游源码本身没有发现这组x86 FTZ/DAZ设置；此处结论针对我们的移植test stack配置遗漏，不把它描述为llama.cpp算法正确性错误。",
    "", "结果文件：fair_4k.json、controls.json、per_layer.json、mechanism.json、same_input_replay.json、subnormal_counts.json、functional_workers.json、provenance.json及raw_context.tar.gz。两层捕获payload保留在远端ignored build目录，SHA256/大小和再生成方法在capture_manifest.json；Git中不加入数百MB张量。全部原始请求/trace和代码来源已保存，无删样本。",
    ""]
(dest/"REPORT_CN.md").write_text("\n".join(md))
write("complete.json",{"complete":True,"model_loads":1,"input_length":4096,"cores":64,
    "fair_matrix_lengths":[4096],"all_64_workers_verified":True,"main_workspace_growth_zero":True,
    "all_samples_preserved":True,"original_ggml_math_unchanged":True,"diagnostic_output_state_equal":True,
    "comparison_method":"torch.equal; bitwise in diagnostic rows means elementwise equality",
    "on_off_captured_output_state_equal":True,"historical_six_length_llama_model_results_require_uniform_policy":True})

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,3.6))
ax=axes[0]
for name,label,color in (("L0","llama, ambient off","#8a71b2"),("L1","llama, FTZ/DAZ on","#39a381"),("G1","G, shared on","#5470a3"),("V1","V, shared on","#c34c48")):
    rows=[r for r in layer_rows if r["variant"]==name]
    ax.errorbar([r["model_layer_index"] for r in rows],[r["median_cpp_ms"] for r in rows],
        yerr=[[r["median_cpp_ms"]-r["min_cpp_ms"] for r in rows],[r["max_cpp_ms"]-r["median_cpp_ms"] for r in rows]],
        fmt="o-",markersize=3,capsize=2,label=label,color=color)
ax.set_yscale("log");ax.set_xlabel("Model layer index (zero based)");ax.set_ylabel("KDA C++ latency (ms)")
ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
ax=axes[1]
delta=[statistics.median(r["per_kda_saved_ms"][i] for r in mechanism) for i in range(20)]
ax.bar(layers,delta,color=["#c34c48" if i in (0,17,18) else "#acafb7" for i in range(20)])
ax.set_xlabel("Model layer index (zero based)");ax.set_ylabel("Paired KDA latency saved by FTZ/DAZ (ms)")
ax.set_title(f'Three outliers explain {m["median_top3_share_of_kda_saved_pct"]:.1f}% of KDA savings',fontsize=10)
ax.grid(axis="y",alpha=.2)
fig.suptitle("Subnormal diagnosis: 64 physical cores, B=1, 4096 tokens",fontsize=11)
fig.text(.5,.01,"Left bars: observed min/max across formal requests. Right bars: median of three direct paired differences.",ha="center",fontsize=8)
fig.tight_layout(rect=(0,.03,1,.94))
for ext in ("pdf","svg","png"):
    target=dest/("ftz_layer_diagnosis."+ext);fig.savefig(target,dpi=180,bbox_inches="tight")
    if ext=="svg":target.write_text("\n".join(x.rstrip() for x in target.read_text().splitlines())+"\n")
plt.close(fig)
print("FLOAT_ENV_EXPORT_COMPLETE",table,{k:v for k,v in m.items() if k!="pairs"},flush=True)
