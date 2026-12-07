"""Append the required current-code direct S3/T8 serving comparison."""
from pathlib import Path
import csv,hashlib,json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;OUT=HERE/"evidence";BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
root=BASE/"s3_t8_v1";d=json.loads((root/"paired.json").read_text());c=json.loads((root/"publication_check.json").read_text())
assert d["collection_complete"] and c["publication_accepted"] and c["direct_t8_check"]["enabled"]
assert len(c["direct_t8_check"]["additional_numeric"])==3
paired=json.loads((OUT/"paired.json").read_text());check=json.loads((OUT/"publication_check.json").read_text())
assert "s3_t8" not in paired["studies"]
paired["studies"]["s3_t8"]=d;check["main_requests"]+=d["main_requests"];check["audited_forward_windows"]+=d["audited_forward_windows"]
for name in ("paired.json","publication_check.json"):
 path=root/name;check["source_sha256"][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
identities={}
for run in ("adjudication_v3","prefill_trend_v2","s3_t8_v1"):
 for path in (BASE/run).glob("load*/raw_samples.jsonl"):
  for line in path.read_text().splitlines():
   r=json.loads(line)
   if r["phase"]=="main":identities.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
assert len(identities)==6 and all(len(v)==1 for v in identities.values())
check["prefill_token_parity_across_all_priority_studies"]=True
check["direct_t8_check"]={"complete":True,"main_requests":d["main_requests"],"native":c["direct_t8_check"],
 "scope":"P64, B1, 8K/16K single EXTEND/one output token; same-process directly paired S3/T8 using current frozen native and common engineering."}
check["acceptance_scope"]="Three configured priority studies, triggered decode cap diagnosis and required P64 S3/T8 check only; full EXP-1..5 matrix remains incomplete."
rows=[{k:v for k,v in r.items() if k!="per_load"} for r in d["rows"]]
with (OUT/"s3_t8.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for name,value in (("paired.json",paired),("publication_check.json",check)):
 (OUT/name).write_text(json.dumps(value,indent=2)+"\n")
report=(OUT/"REPORT_CN.md").read_text().replace("及必要S3/T8直接 serving","").replace("（含G→S64、S64→S1及必要S3/T8直接 serving）","（含G→S64、S64→S1）")
lines=["","## 当前冻结T8：直接serving核查","",
 "补充需求在保留S3时要求的8K/16K直接对照已完成。T8是scope0、per-team barrier、双槽Prepared和末尾head-completion barrier；其prepare按rank分chunk。不能称它为naive global-barrier。",
 "两端使用相同公共graph；新graph S3与冻结S3、T8与S3的输出及两类state逐位验证通过。旧约1.09×是相对A1的非直接推导，且2×4K/32输出，不能沿用来解释本轮。",
 "| L | 指标 | S3 ms | T8 ms | 直接S3→T8 × | load min–max | median/max A/A % |","|---|---|---:|---:|---:|---|---|"]
for r in rows:
 if r["metric"] not in ("prefill_kernel_ms","layer1_ms","model_forward_ms","ttft_ms"):continue
 lines.append(f"| {r['length']} | {r['metric']} | {r['baseline_ms']:.6f} | {r['candidate_ms']:.6f} | {r['paired_gm']:.4f} | {r['load_min']:.4f}–{r['load_max']:.4f} | {r['median_aa_pct']:.3f}/{r['max_aa_pct']:.3f} |")
lines+=["","S3→T8与S3→Shared是不同直接边，不能相乘或倒数拼成T8→Shared主收益；kernel/layer/model/TTFT分别按同边配对报告。",
 f"本轮含所有条件对照的主计时样本数={check['main_requests']}；forward窗口={check['audited_forward_windows']}。"]
(OUT/"REPORT_CN.md").write_text(report+"\n".join(lines)+"\n")
(OUT/"all_priority_done.json").write_text(json.dumps({"complete":True,"main_requests":check["main_requests"]},indent=2)+"\n")
print("PRIORITY_DIRECT_T8_SUMMARY_COMPLETE",check["main_requests"],flush=True)
