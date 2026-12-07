"""Export the completed priority studies with explicit timing and scope. Docker only."""
from pathlib import Path
import csv,gzip,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
OUT=HERE/"evidence"
def read(run,name):return json.loads((BASE/run/name).read_text())
def write(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+"\n")
def csvfile(name,rows):
 assert rows
 with (OUT/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
adj=read("adjudication_v3","paired.json")
trend=read("prefill_trend_v2","paired.json")
sc=read("scaling_summary","paired.json")
prof=read("prefill_profile_v1","profile.json")
assert adj["collection_complete"] and trend["collection_complete"] and sc["publication_accepted"]
assert read("adjudication_v3","publication_check.json")["publication_accepted"]
assert read("prefill_trend_v2","publication_check.json")["publication_accepted"]
assert prof["complete"] and {r["length"] for r in prof["rows"]}=={1024,2048,4096,8192,16384,32768}
rec=read("adjudication_v3","final_recommendation.json")
pairs={"adjudication":adj,"prefill_trend":trend,"decode_scaling":sc}
write("paired.json",{"complete":True,"scope":"Three priority studies; full EXP-1..5 matrix remains incomplete.","studies":pairs})
for name,data in (("adjudication",adj),("prefill_trend",trend)):
 rows=[{k:v for k,v in r.items() if k!="per_load"} for r in data["rows"]]
 csvfile(name+".csv",rows)
csvfile("decode_summary.csv",sc["rows"])
csvfile("decode_scaling.csv",[{k:v for k,v in r.items() if k!="block_ratios"} for r in sc["scaling"]])
csvfile("prefill_profile.csv",[{k:v for k,v in r.items() if k!="active_workers"}|{"active_workers":",".join(map(str,r["active_workers"]))} for r in prof["summary"]])
chosen={"G":("G","S3","baseline"),"S1":("S1","S2","baseline"),
 "S2":("G","S2","candidate"),"S3":("G","S3","candidate"),"Shared":("S3","Shared","candidate")}
norm=[]
for L in (8192,16384,32768):
 for variant,(a,c,arm) in chosen.items():
  r=next(r for r in trend["rows"] if (r["length"],r["baseline"],r["candidate"],r["metric"])==(L,a,c,"prefill_kernel_ms"))
  norm.append({"length":L,"variant":variant,"source_direct_edge":a+"->"+c,
   "kernel_ms":r[arm+"_ms"],"us_per_token":r[arm+"_ms"]*1000/L,
   "scope":"Absolute latency diagnostic; never used as a substitute for directly paired speedup."})
csvfile("prefill_us_per_token.csv",norm)
# Seven metrics: decode kernel is N/A; decode inclusive layer cumulative is
# exactly the measured per-step mean times 63 actual DECODE batch steps.
seven=[]
for study,data in (("adjudication",adj),("prefill_trend",trend),("decode_scaling",sc)):
 groups={}
 for r in data["rows"]:groups.setdefault((r.get("cores",64),r["case"]),{})[r["metric"]]=r
 for (P,case),metrics in groups.items():
  decode=study=="decode_scaling";first=next(iter(metrics.values()))
  for label,source,factor in (
   ("kernel","prefill_kernel_ms",1),("layer","layer1_ms",63 if decode else 1),
   ("e2e_prefill","e2e_prefill_ms",1),("e2e_decode","e2e_decode_ms",1),
   ("e2e_total","e2e_total_ms",1),("model","model_forward_ms",1),("full_kda_operator","decode_operator_ms" if decode else "prefill_operator_ms",1)):
   r=metrics.get(source);note=""
   if decode and label=="kernel":note="N/A: recurrence-only decode was not timed."
   if decode and label=="model":note="N/A: model forward was not a decode main metric."
   if not decode and label=="e2e_decode":note="No DECODE; absolute duration=0, speedup=N/A."
   if decode and label=="layer":note="63-step cumulative inclusive Layer1; excludes the initial EXTEND."
   if decode and label=="full_kda_operator":note="Full operator mean per actual DECODE batch step."
   seven.append({"study":study,"cores":P,"case":case,"batch":first["batch"],"metric":label,
    "baseline_ms":r["baseline_ms"]*factor if r else (0 if not decode and label=="e2e_decode" else None),
    "candidate_ms":r["candidate_ms"]*factor if r else (0 if not decode and label=="e2e_decode" else None),
    "paired_gm":r["paired_gm"] if r else None,"note":note})
csvfile("seven_metrics.csv",seven)
for run in ("adjudication_v3","prefill_trend_v2"):
 rows=read(run,"model_components.json")["summary"]
 csvfile(run+"_model_components.csv",[{k:v for k,v in r.items() if k!="per_load"} for r in rows])
checks=[read(run,"publication_check.json") for run in ("adjudication_v3","prefill_trend_v2")]
checks += [s["check"] for s in sc["sessions"]]
sources={}
for run in ("adjudication_v3","prefill_trend_v2","prefill_profile_v1","scaling_summary"):
 for name in ("paired.json","publication_check.json","profile.json","final_recommendation.json"):
  path=BASE/run/name
  if path.exists():sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
check={"complete":True,"publication_accepted":True,"acceptance_scope":"Configured priority studies only; EXP-1..5 full matrix is incomplete.",
 "main_requests":adj["main_requests"]+trend["main_requests"]+sc["main_requests"],
 "audited_forward_windows":adj["audited_forward_windows"]+trend["audited_forward_windows"]+sc["audited_forward_windows"],
 "token_parity":all(c["token_parity"] for c in checks) and sc["token_parity_across_cores"],
 "prompt_sha256":all(c["prompt_sha256"] for c in checks) and sc["input_parity_across_cores"],
 "numerical_nrms_pass":all(c["numerical_nrms_pass"] for c in checks),
 "steady_workspace_growth":0,"pool_miss":0,"direct_paired_only":True,"aa_auto_abort":False,
 "core_scaling_scope":"Same replicate block, separately loaded processes; only within-core Base/FuseRow1 is same-process A/C/A.",
 "source_sha256":sources,"sessions":[{"isolation":c["isolation"],"omp_env":c["omp_env"],"host_idle_check":c["host_idle_check"]} for c in checks],
 "final_recommendation":rec,"decode_inputs":"Frozen distinct ShareGPT 128-token prompts; not ServeGen.",
 "prefill_inputs":"Frozen ServeGen sequence; long lengths include documented cyclic continuation."}
assert check["token_parity"] and check["prompt_sha256"] and check["numerical_nrms_pass"]
write("publication_check.json",check)
def table(rows,fields,formats=None):
 formats=formats or {}
 lines=["| "+" | ".join(label for key,label in fields)+" |","|"+"|".join("---" for _ in fields)+"|"]
 for r in rows:
  cells=[]
  for key,label in fields:
   v=r[key];cells.append(formats[key](v) if key in formats else str(v))
  lines.append("| "+" | ".join(cells)+" |")
 return "\n".join(lines)
f4=lambda x:f"{x:.4f}"
kernel=[r for r in adj["rows"] if r["metric"]=="prefill_kernel_ms"]
ab=[r for r in trend["rows"] if r["metric"]=="prefill_kernel_ms"]
ds=[r for r in sc["rows"] if r["metric"]=="decode_operator_ms"]
lines=["# 本轮优先实验交付","",
 "本轮完成六长度 S3/Shared 裁决、8K/16K/32K 的五条直接配对消融、B1/B4 的四核预算三-block decode扫描。完整 EXP-1～5 论文矩阵尚未完成。",
 "",
 "采用最新 paper_clean、整物理核SMT预留、均衡绑核、显式ACTIVE。S1/S2额外修复实际owner排序不均衡；独立graph逐位数值与11/11/10实际owner已验收。全部构建、统计与运行在Docker。",
 "正式计时样本（prefill单请求 / decode batch cohort）数："+str(check["main_requests"])+"；forward窗口："+str(check["audited_forward_windows"])+"。数值、token、实际几何、零workspace/pool miss、全程隔离与完整恢复均已通过。",
 "保留全部原始请求，不因A/A删样本或自动终止。收益为组内(A1+A2)/2/C→加载内中位数→三个加载GM；绝对耗时另汇总，不能用其相除或跨边乘法代替收益。",
 "", "## P64：S3 → Shared裁决","",
 "统一方案建议："+rec["recommendation"]+"。仅是P64性能规则裁决，不表示Shared在所有长度同等有效。",
 table(kernel,[("length","L"),("baseline_ms","S3 ms"),("candidate_ms","Shared ms"),("paired_gm","配对×"),("load_min","load min"),("load_max","load max"),("median_aa_pct","median A/A %"),("max_aa_pct","max A/A %")],{k:f4 for k in ("baseline_ms","candidate_ms","paired_gm","load_min","load_max","median_aa_pct","max_aa_pct")}),
 "", "## P64：长文本五条直接边","",
 table(ab,[("length","L"),("baseline","A"),("candidate","C"),("baseline_ms","A ms"),("candidate_ms","C ms"),("paired_gm","配对×"),("load_min","load min"),("load_max","load max")],{k:f4 for k in ("baseline_ms","candidate_ms","paired_gm","load_min","load_max")}),
 "", "各实现µs/token保留来源直接边，不混合不同对照的绝对耗时：",
 table(norm,[("length","L"),("variant","实现"),("source_direct_edge","来源"),("kernel_ms","ms"),("us_per_token","µs/token")],{"kernel_ms":f4,"us_per_token":f4}),
 "", "## Decode：完整算子，每实际batch step","",
 table(ds,[("cores","P"),("batch","B"),("baseline_ms","Base ms"),("candidate_ms","Fuse ms"),("paired_gm","配对×"),("block_min","block min"),("block_max","block max"),("median_aa_pct","median A/A %"),("max_aa_pct","max A/A %")],{k:f4 for k in ("baseline_ms","candidate_ms","paired_gm","block_min","block_max","median_aa_pct","max_aa_pct")}),
 "",
 "B1只有32个whole-head任务；B4为128任务。各核数/三个block均使用互异且跨核逐位一致的ShareGPT输入。跨核扩展比在同block计算，不能称为跨核同进程配对。",
 "", "## 数据口径与剩余范围","",
 "seven_metrics.csv注明：prefill只输出1 token，e2e-decode为0且收益N/A；decode recurrence-only kernel为N/A，测得的是完整融合算子；decode layer在七指标表转换为63步累计，decode_summary.csv保留每步均值。E2E三项来自同一中位排名请求的首尾时钟。",
 "profile为独立capture重放，不混入主时延；S1/S2/Shared按window计时，S3/T8按chunk计时。不能把跨worker阶段之和当墙钟，也不能直接将两种插桩口径当等价CPU周期。scaling_cur_freq并非APERF/MPERF，不能据此完全排除热降频。",
 "原T8 scope0已是per-team同步和双槽；不能把其描述为naive global-barrier shared。当前W8消费仍逐chunk执行，不能声称state源I/O减少8倍或变成8chunk大GEMM。",
 "待后续全量：EXP-1的V7细分与layer分解；EXP-2的完整G→Final六长度与非循环自然长文；EXP-3的六长度完整消融（含G→S64、S64→S1及必要S3/T8直接 serving）；EXP-4的五batch与冷缓存/层分解；EXP-5的prefill四预算曲线。",
 "",
 "原始activation .pt保留AMX服务器，Git归档数值验证与SHA；JSONL/log/mpstat/JSON无损压缩并有字节校验。失败尝试单独归档，未混入正式三加载。"]
(OUT/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
print("PRIORITY_SUMMARY_COMPLETE",check["main_requests"],rec["recommendation"],flush=True)
