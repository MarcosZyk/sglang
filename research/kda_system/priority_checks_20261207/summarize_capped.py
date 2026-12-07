"""Merge any triggered cap diagnosis into the priority evidence."""
from pathlib import Path
import csv,json,hashlib
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;OUT=HERE/"evidence"
BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
plan=json.loads((OUT/"capped_plan.json").read_text())
paired=json.loads((OUT/"paired.json").read_text());check=json.loads((OUT/"publication_check.json").read_text())
assert "decode_capped" not in paired["studies"]
rows=[];studies=[];recommendations=[]
for P in plan["selected_cores"]:
 root=BASE/f"decode_capped_p{P}_v1"
 d=json.loads((root/"paired.json").read_text());c=json.loads((root/"publication_check.json").read_text())
 assert d["collection_complete"] and c["publication_accepted"] and c["capped_decode_fix"]["enabled"]
 assert len(c["capped_decode_fix"]["additional_numeric"])==3
 studies.append({"cores":P,"data":d,"check":c})
 rows += [{k:v for k,v in r.items() if k!="per_load"} for r in d["rows"]]
 check["main_requests"]+=d["main_requests"];check["audited_forward_windows"]+=d["audited_forward_windows"]
 for name in ("paired.json","publication_check.json"):
  path=root/name;check["source_sha256"][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 b1=next(r for r in d["rows"] if r["batch"]==1 and r["metric"]=="decode_operator_ms")
 b4=next(r for r in d["rows"] if r["batch"]==4 and r["metric"]=="decode_operator_ms")
 layer_ok=all(r["paired_gm"]>=.98 for r in d["rows"] if r["metric"]=="layer1_ms")
 recommendations.append({"cores":P,"b1_all_loads_win":b1["load_min"]>1,"b4_no_gt_2pct_regression":b4["paired_gm"]>=.98,
  "layers_no_gt_2pct_regression":layer_ok,"recommend_opt_in_capped":b1["load_min"]>1 and b4["paired_gm"]>=.98 and layer_ok})
identities={}
roots=[BASE/s["run"] for s in paired["studies"]["decode_scaling"]["sessions"]]+[BASE/f"decode_capped_p{P}_v1" for P in plan["selected_cores"]]
for root in roots:
 for raw in root.glob("load*/raw_samples.jsonl"):
  for line in raw.read_text().splitlines():
   r=json.loads(line)
   if r["phase"]=="main" and r["job"]["kind"]=="decode":identities.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
assert len(identities)==2 and all(len(values)==1 for values in identities.values())
check["decode_token_parity_across_primary_and_capped"]=True
paired["studies"]["decode_capped"]=studies
check["capped_decode"]={"triggered":plan["triggered"],"recommendations":recommendations,
 "scope":"Three independent loads at each affected budget; same-process direct FuseRow1/Capped and B4 controls. Main Base/FuseRow1 four-budget curve remains the primary scaling result."}
if studies:check["acceptance_scope"]="Three configured priority studies plus triggered capped-decode diagnosis; full EXP-1..5 matrix remains incomplete."
for name,data in (("paired.json",paired),("publication_check.json",check)):
 (OUT/name).write_text(json.dumps(data,indent=2)+"\n")
if rows:
 with (OUT/"decode_capped.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
report=(OUT/"REPORT_CN.md").read_text()
lines=["","## 条件线程裁剪验证",""]
if not studies:
 lines+=["三block扫描没有满足预先规定的稳定退化触发条件，未启动cap性能试验。准备代码不表示已编译或完成性能验证。"]
else:
 lines+=["在稳定退化的核数档位完成独立三加载 FuseRow1→Capped 同进程配对，B1/B4共用常量cache和workspace。相同算术，唯一native修改是whole-head region的线程数=min(P,BH)。",
  "64次recurrent replay逐步输出/conv state/recurrent state逐位一致；真实生成token、零workspace/pool miss及隔离恢复均验收。",
  "| P | B | 指标 | 默认 ms | Capped ms | 配对× | load min–max | median/max A/A % |",
  "|---|---|---|---:|---:|---:|---|---|"]
 for r in rows:
  if r["metric"] not in ("decode_operator_ms","layer1_ms"):continue
  lines.append(f"| {r['cores']} | {r['batch']} | {r['metric']} | {r['baseline_ms']:.6f} | {r['candidate_ms']:.6f} | {r['paired_gm']:.4f} | {r['load_min']:.4f}–{r['load_max']:.4f} | {r['median_aa_pct']:.3f}/{r['max_aa_pct']:.3f} |")
 lines+=["", "是否建议启用（针对已验证预算）："+json.dumps(recommendations,ensure_ascii=False),
  "此对照测量缩小OpenMP团队的整体效果，包含region调度/同步和可能的频率影响；不把全部差额冒称单次barrier耗时。"]
lines+=["",f"包含条件诊断后的主cohort总数={check['main_requests']}；forward窗口={check['audited_forward_windows']}。"]
(OUT/"REPORT_CN.md").write_text(report+"\n".join(lines)+"\n")
(OUT/"primary_and_capped_done.json").write_text(json.dumps({"complete":True,"main_requests":check["main_requests"]},indent=2)+"\n")
print("PRIORITY_CAPPED_SUMMARY_COMPLETE",len(studies),check["main_requests"],flush=True)
