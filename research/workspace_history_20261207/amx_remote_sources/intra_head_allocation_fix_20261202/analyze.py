"""Aggregate request-level paired seven metrics and worker profiles. Docker only."""
from pathlib import Path
import datetime,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
METRICS=("prefill_kernel_ms","prefill_layer_ms","e2e_prefill_ms","decode_kernel_ms",
         "decode_layer_ms","e2e_decode_ms","e2e_total_ms")
LABELS=("prefill-kernel","prefill-KDA-layer","e2e-prefill","decode-kernel",
        "decode-KDA-layer","e2e-decode","e2e-total")
med=statistics.median
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
statuses=[json.loads(p.read_text())|{"_dir":str(p.parent)} for p in sorted((OUT/"serving").glob("*/status.json"))]
main=[s for s in statuses if s["fixed_variant"]=="paired" and s["measurement_kind"]=="phase_wall"]
obs=[s for s in statuses if s["measurement_kind"]=="observer"]
assert len(main)==3 and {s["seed"] for s in main}=={0,1,2}
assert len(obs)==3
assert all(s["complete"] and s["output_parity"] for s in statuses)
outputs=[r["output_ids"] for s in statuses for r in s["rows"]]
assert all(o==outputs[0] for o in outputs)
processes=[];all_pairs={}
for s in main:
    rows={r["arm"]:r for r in s["rows"]}
    bypair={}
    for pair in s["pairs"]:
        key=pair["baseline"]+"->"+pair["candidate"]
        samples=[rows[a]["metrics"] for a in pair["arms"]]
        entry={m:{"baseline_ms":(samples[0][m]+samples[2][m])/2,
                  "candidate_ms":samples[1][m],
                  "speedup":((samples[0][m]+samples[2][m])/2)/samples[1][m],
                  "aa":abs(samples[0][m]-samples[2][m])/((samples[0][m]+samples[2][m])/2)}
               for m in METRICS}
        bypair.setdefault(key,[]).append(entry)
    for key,rounds in bypair.items():
        values={m:{"baseline_ms":med(r[m]["baseline_ms"] for r in rounds),
            "candidate_ms":med(r[m]["candidate_ms"] for r in rounds),
            "speedup":med(r[m]["speedup"] for r in rounds),
            "aa_max":max(r[m]["aa"] for r in rounds),
            "aa_median":med(r[m]["aa"] for r in rounds)} for m in METRICS}
        all_pairs.setdefault(key,[]).append({"seed":s["seed"],"values":values,"rounds":rounds})
    processes.append({"seed":s["seed"],"directory":s["_dir"],"main_requests":len(s["rows"]),
        "warmups":len(s["warmups"]),"pair_counts":{k:len(v) for k,v in bypair.items()}})
summary={}
for key,ps in all_pairs.items():
    summary[key]={m:{"baseline_ms":med(p["values"][m]["baseline_ms"] for p in ps),
        "candidate_ms":med(p["values"][m]["candidate_ms"] for p in ps),
        "speedup_gm":gm(p["values"][m]["speedup"] for p in ps),
        "process_range":[min(p["values"][m]["speedup"] for p in ps),max(p["values"][m]["speedup"] for p in ps)],
        "process_speedups":[p["values"][m]["speedup"] for p in ps],
        "aa_max":max(p["values"][m]["aa_max"] for p in ps),
        "aa_median":med(r[m]["aa"] for p in ps for r in p["rounds"]),
        "candidate_requests":sum(len(p["rounds"]) for p in ps)}
        for m in METRICS}
# A8/T8 are compared through the same A1 baseline in each process; explicit derived contrast.
derived={}
for metric in METRICS:
    vals=[]
    for p_a,p_t in zip(all_pairs["head_value_only->head_private_window"],all_pairs["head_value_only->head_team"]):
        assert p_a["seed"]==p_t["seed"]
        vals.append(p_t["values"][metric]["speedup"]/p_a["values"][metric]["speedup"])
    derived[metric]={"speedup_gm":gm(vals),"process_range":[min(vals),max(vals)],"process_speedups":vals,
       "method":"ratio of two paired contrasts against A1 within each process; not a direct A8/T8 pair"}
columns=["cpu","domain","team","rank","prep_ms","consume_ms","wait_ms","loop_ms",
         "affinity_count","thread_cpu_ms","prep_cpu_ms","consume_cpu_ms","wait_cpu_ms","prep_calls","consume_calls","prepared_bytes"]
profiles={}
for s in obs:
    trace=[json.loads(line) for line in (Path(s["_dir"])/"layer_trace.jsonl").read_text().splitlines() if line.strip()]
    samples=[]
    for t in trace:
        if t["phase"]!="main" or t["mode"]!="EXTEND":continue
        assert t["tokens"]==4096 and t["batch_size"]==1
        for w in t["worker_profiles"]:
            active=[r for r in w if r[14]>0]
            longest=max(active,key=lambda r:r[7])
            partner=next((r for r in active if r[2]==longest[2] and r[3]!=longest[3]),None)
            samples.append({"critical":dict(zip(columns,longest)),
                "partner":dict(zip(columns,partner)) if partner else None,
                "prep_cpu_sum_ms":sum(r[10] for r in active),
                "consume_cpu_sum_ms":sum(r[11] for r in active),
                "wait_cpu_sum_ms":sum(r[12] for r in active),
                "prep_calls":sum(r[13] for r in active),
                "consume_calls":sum(r[14] for r in active)})
    assert len(samples)==4
    profiles[s["fixed_variant"]]={"samples":samples,
        "median":{k:med(x[k] for x in samples) for k in ("prep_cpu_sum_ms","consume_cpu_sum_ms","wait_cpu_sum_ms","prep_calls","consume_calls")},
        "critical_median":{k:med(x["critical"][k] for x in samples) for k in ("prep_ms","consume_ms","wait_ms","loop_ms","thread_cpu_ms")}}
validation=json.loads((OUT/"validation.json").read_text())
receipt=json.loads((ROOT/".cache/torch_extensions/kda_head_reuse_20261202/receipt.json").read_text())
result={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "model_revision":main[0]["model_revision"],"image_digest":main[0]["image_digest"],
 "scope":"A3B layer1, B1/H32/D128, 64 physical cores, 8192 input/32 output; two 4K EXTEND plus 31 DECODE",
 "pairs":summary,"derived_A8_to_T8":derived,"processes":processes,"raw_pair_summaries":all_pairs,
 "profiles":profiles,"validation":validation|{"core_rows":[],"graph_rows":[]},
 "output_parity":True,"main_requests":sum(len(s["rows"]) for s in main),"observer_requests":sum(len(s["rows"]) for s in obs),
 "build_receipt":receipt,"analysis_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "limitations":["Only this workload; no complete workload-matrix GM","A/A above 5% fails project acceptance",
 "Observed allocation-fix effect includes initialization and persistent layout/lifetime",
 "Profile phase clocks are independent observer data; CPU sums are not wall time",
 "Old December1 data are not directly combined with current paired campaign"]}
(OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
lines=["# 临时缓冲复用后的 KDA 收益（2026-12-02）","",
"以下七项指标来自同一轮真实 A3B serving。A1=私有 W1，A8=私有 W8，T8=共享 W8；下表三路均已修正为跨调用复用。",
"A3B layer1，B1/H32/D128、64 物理核、8192 输入/32 输出；实际为两次 4K EXTEND 与 31 次 DECODE。","",
"| 指标 | A1 基线 ms（A8 对照） | A8 ms | A1→A8 | 进程范围 | A1 基线 ms（T8 对照） | T8 ms | A1→T8 | 进程范围 | 最大 A/A |",
"|---|---:|---:|---:|---|---:|---:|---:|---|---:|"]
for m,label in zip(METRICS,LABELS):
    a=summary["head_value_only->head_private_window"][m];t=summary["head_value_only->head_team"][m]
    ar=a["process_range"];tr=t["process_range"]
    lines.append(f"| {label} | {a['baseline_ms']:.3f} | {a['candidate_ms']:.3f} | {a['speedup_gm']:.3f}× | {ar[0]:.3f}–{ar[1]:.3f}× | {t['baseline_ms']:.3f} | {t['candidate_ms']:.3f} | {t['speedup_gm']:.3f}× | {tr[0]:.3f}–{tr[1]:.3f}× | {max(a['aa_max'],t['aa_max']):.1%} |")
lines += ["","每次模型加载内，每个候选前后各执行一个相同 baseline 请求。三次独立模型加载，每进程四轮、每轮六组配对，组顺序随机；共 216 个主请求。每组先取四轮配对比的中位，再对三进程取几何平均。绝对毫秒分别取中位，不要求相除等于展示 GM。B1 每请求就是一个 cohort，E2E 三项保留同一请求的时钟。","",
"## 消除调用级申请释放的直接效果","",
"下表旧实现与复用版本在本轮同一模型加载中直接配对；包含消除值初始化、缓冲持久化与布局/生命周期变化，不能单独叫作 malloc 指令成本。","",
"| 路径 | 旧 prefill-kernel ms | 新 ms | 旧→新 | 三进程范围 | 最大 A/A |",
"|---|---:|---:|---:|---|---:|"]
for old,new,label in (("old_head_value_only","head_value_only","A1"),("old_head_private_window","head_private_window","A8"),("old_head_team","head_team","T8")):
    x=summary[old+"->"+new]["prefill_kernel_ms"];r=x["process_range"]
    lines.append(f"| {label} | {x['baseline_ms']:.3f} | {x['candidate_ms']:.3f} | {x['speedup_gm']:.3f}× | {r[0]:.3f}–{r[1]:.3f}× | {x['aa_max']:.1%} |")
lines += ["","每组所有七指标、逐进程比值和逐配对 A/A 在 [summary.json](summary.json)；原始 [serving](serving/) 保留逐请求/逐层时钟与控制文件。12 个候选请求/配对关系，外加 24 个对应 baseline 请求。","",
"## 单 head owner 到 value-only","",
"| 指标 | 同代码 O1 ms | A1 ms | O1→A1 | 进程范围 | 最大 A/A |",
"|---|---:|---:|---:|---|---:|"]
for m,label in zip(METRICS,LABELS):
    x=summary["head_owner->head_value_only"][m];r=x["process_range"]
    lines.append(f"| {label} | {x['baseline_ms']:.3f} | {x['candidate_ms']:.3f} | {x['speedup_gm']:.3f}× | {r[0]:.3f}–{r[1]:.3f}× | {x['aa_max']:.1%} |")
lines += ["","O1 与 A1 使用相同修正后的 core、输出路径和微内核质量，O1 的 pv=1、A1 的 pv=2。O1 仍使用 64-worker 并行区，B1/H32 有 32 个活跃 head owner，不能称为单独 32-worker 进程实验。","",
"## 修正和验证","",
"每个原生 worker 持久保留 PrepWork、各 RV 的 RowWork 和私有 Prepared 容量；调用线程持久保留共享缓冲、chunks、CPU/team 映射和 barrier。准备存储统一使用不做整块初始化的容量分配，必要的 coeff/tail/尾 chunk 清零仍保留。reuse_workspace=false 继续提供调用内生命周期。brgemm_release 仍每 worker 每次调用执行，第三方/输出 Tensor 的资源分配不被缓存增长计数覆盖。",
f"core 共 {validation['core_comparisons']} 次输出/state 逐位比对、完整 graph {validation['graph_comparisons']} 次比对全部通过。预热后的 {validation['growth']['steady_calls']} 次交替配置执行新增缓存扩容为 {validation['growth']['new_growths']}；主请求及 observer 请求共 {len(outputs)} 个的输出 token IDs 全部一致。","",
"## 独立 observer 阶段（单次 4K）","",
"| 修正后路径 | preparation CPU sum ms | consume CPU sum ms | wait CPU sum ms | 最长 loop worker wait ms |",
"|---|---:|---:|---:|---:|"]
for variant,label in (("head_value_only","A1"),("head_private_window","A8"),("head_team","T8")):
    p=profiles[variant];v=p["median"];c=p["critical_median"]
    lines.append(f"| {label} | {v['prep_cpu_sum_ms']:.3f} | {v['consume_cpu_sum_ms']:.3f} | {v['wait_cpu_sum_ms']:.3f} | {c['wait_ms']:.3f} |")
lines += ["","observer 每路径一次独立加载、1 次预热、2 个主请求，对应 4 次选定层 4K profile。阶段时钟有扰动，CPU sum 是全部 worker 的累计时间；最长 loop 的起点在各 worker scratch 获取后，并非共同时间原点下严格最晚完成线程。不得把阶段中位相加当作正式 wall-time 因果分解。","",
"## 数据限制与复现","",
"超过 5% 的 A/A 不满足项目正式收益门槛。没有通过门槛的数字用于本负载诊断，不能扩展为所有输入/batch 或论文正式 GM；prefill 修改也不能用于归因 decode/E2E 的全部差异。12月1日历史毫秒不与本轮混合汇总，消除分配的收益以本轮旧→新配对为准。","",
"构建/执行/统计全部在 Docker amx-a3b-bench；测试持有 pipeline lock，暂停并恢复 amx-explore。","",
f"模型 revision：{result['model_revision']}。镜像：{result['image_digest']}。",
f"修正候选 SHA256：{receipt['fixed_candidate_sha256']}；诊断二进制 SHA256：{receipt['binary_sha256']}。",
"源码与入口位于 research/kda_system/intra_head_allocation_fix_20261202；patch_and_build.py、build_serving.py、validate.py、run_campaign_host.sh、analyze.py。候选落地状态与原始候选 SHA 见 build receipt 与最终交付记录。"]
(OUT/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
print("REUSE_ANALYSIS_COMPLETE")
print(json.dumps({k:{m:v["speedup_gm"] for m,v in vals.items()} for k,vals in summary.items()},indent=2))
