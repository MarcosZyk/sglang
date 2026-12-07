"""Audit and losslessly archive a priority experiment after restoration."""
from pathlib import Path
import argparse,gzip,hashlib,json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--config",required=True);p.add_argument("--loads",type=int,default=3);p.add_argument("--diagnostic",action="store_true");a=p.parse_args()
root=BASE/a.run;config=json.loads(Path(a.config).read_text())
if a.diagnostic:
 data=json.loads((root/"paired.json").read_text()) if (root/"paired.json").exists() else {};restore_path=root/"isolation/restored.json"
 restore=json.loads(restore_path.read_text()) if restore_path.exists() else None
 if restore:assert restore["complete"] and not restore["errors"] and not restore["affinity_mismatches"]
 check={"complete":False,"diagnostic_only":True,"publication_accepted":False,"restoration_complete":restore.get("complete") if restore else None}
else:
 from audit_session import audit
 data,check=audit(root,config,a.loads)
out=HERE/"evidence"/a.run;assert not (out/"file_manifest.json").exists();out.mkdir(parents=True,exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest=[]
for source in sorted(root.rglob("*")):
 if not source.is_file() or source.suffix in (".pt",".tmp"):continue
 raw=source.read_bytes();target=out/"raw"/source.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
 if source.suffix in (".jsonl",".log",".json",".mpstat") or source.name=="STOP":
  target=target.with_suffix(target.suffix+".gz")
  with target.open("wb") as f:
   with gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:z.write(raw)
 else:target.write_bytes(raw)
 manifest.append({"artifact":str(target.relative_to(out)),"source":str(source),"raw_sha256":sha(raw),"artifact_sha256":sha(target.read_bytes()),"raw_bytes":len(raw)})
for name in ("publication_check.json","summary.csv","host_summary.json","protocol_check.json"):
 if (root/name).exists():(out/name).write_bytes((root/name).read_bytes())
lines=["# 优先实验："+a.run,"",
 "最新 paper_clean 实现；A3B decoder layer1；全部运行/统计在Docker。结果仅覆盖本配置，不表示EXP-1～5完整矩阵已完成。",
 "收益：臂内中位数→每组(A1+A2)/2/C→每加载组中位数→3加载GM。绝对毫秒另取跨加载中位数，不以绝对耗时相除替代配对收益。",
 "A/A只透明记录，完整保留所有请求，无自动噪声中断或删样本。Decode使用冻结的互异ShareGPT输入，prefill使用已标明来源的ServeGen循环序列。",
 "没有DECODE的1-token prefill，e2e-decode=0，收益N/A。Decode本轮测的是完整KDA算子，recurrence-only kernel未单独计时，写N/A。",
 "",
 f"publication_accepted={check.get('publication_accepted',False)}；独立加载={a.loads if not a.diagnostic else '热身/配置检查'}；主请求={data.get('main_requests',0)}；forward窗口={data.get('audited_forward_windows',0)}。"]
if not a.diagnostic:
 lines+=["",f"预留{config['cores']}计算物理核与4服务物理核的全部SMT；外部可运行用户线程覆盖0；恢复完整。数值、token parity、实际几何与workspace/pool miss已验收。",
 "", "| case | 指标 | 基线 ms | 候选 ms | 配对 GM × | load范围 × | median/max A/A % | ≤5% / ≤10% / 总pairs |",
 "|---|---|---:|---:|---:|---|---|---|"]
 order={"prefill_kernel_ms":0,"layer1_ms":1,"e2e_prefill_ms":2,"e2e_decode_ms":5,"e2e_total_ms":6,"decode_operator_ms":7,"model_forward_ms":8,"ttft_ms":9,"prefill_operator_ms":10,"all_kda_operator_ms":11}
 for r in sorted(data["rows"],key=lambda r:(r["case"],order.get(r["metric"],99))):
  lines.append(f"| {r['case']} | {r['metric']} | {r['baseline_ms']:.6f} | {r['candidate_ms']:.6f} | {r['paired_gm']:.4f} | {r['load_min']:.4f}–{r['load_max']:.4f} | {r['median_aa_pct']:.3f}/{r['max_aa_pct']:.3f} | {r['passed_pairs_5pct']}/{r['passed_pairs_10pct']}/{r['total_pairs']} |")
 lines+=["","Decode算子/layer为每个实际DECODE batch step的63步均值；E2E为同一个中位排名请求的phase时钟，逐请求时钟保留。原始cohort中E2E三项可加；汇总中位数不要求相加。"]
 if a.loads==1:lines+=["","这是单block单核数会话。publication_accepted=false表示需与其它两block同核数会话联合审计，并非本会话测试失败。"]
(out/"REPORT_CN.md").write_text("\n".join(lines)+"\n")
(out/"file_manifest.json").write_text(json.dumps({"complete":True,"diagnostic_only":a.diagnostic,"publication_accepted":check.get("publication_accepted",False),
 "scope":"All raw requests and host/helper evidence preserved without filtering. Activation .pt remains on server, with numeric SHA receipts.",
 "archive_bundle_source_sha256":{x.name:sha(x.read_bytes()) for x in HERE.glob("*") if x.is_file()},"artifacts":manifest},indent=2)+"\n")
print("PRIORITY_ARCHIVE_COMPLETE",a.run,len(manifest),check.get("publication_accepted",False),flush=True)
