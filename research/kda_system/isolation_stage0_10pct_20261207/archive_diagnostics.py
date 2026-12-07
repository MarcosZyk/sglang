"""Preserve setup checks and the aborted campaign without changing raw evidence."""
from pathlib import Path
import argparse,gzip,hashlib,json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
ROOT=Path("/workspace/reports/kda_system/isolation_stage0_10pct_20261207")
p=argparse.ArgumentParser();p.add_argument("runs",nargs="+");a=p.parse_args()
OUT=HERE/"evidence/diagnostics";OUT.mkdir(parents=True,exist_ok=True)
manifest=[];sessions=[]
for run in a.runs:
 source_root=ROOT/run
 if not source_root.exists():continue
 paired_path=source_root/"paired.json";paired=json.loads(paired_path.read_text()) if paired_path.exists() else {}
 restore_path=source_root/"isolation/restored.json";restore=json.loads(restore_path.read_text()) if restore_path.exists() else None
 state={"run":run,"diagnostic_only":True,"publication_accepted":False,
  "main_requests":paired.get("main_requests",0),"complete_three_loads":paired.get("complete_three_loads",False),
  "restoration_complete":restore.get("complete") if restore else None,
  "session_error_recorded":(source_root/"isolation/session_error.json").exists()}
 if restore:assert restore["complete"] and not restore["errors"] and not restore["affinity_mismatches"],restore
 sessions.append(state)
 for source in sorted(source_root.rglob("*")):
  if not source.is_file() or source.suffix==".pt":continue
  raw=source.read_bytes();target=OUT/"raw"/run/source.relative_to(source_root)
  target=target.with_suffix(target.suffix+".gz");target.parent.mkdir(parents=True,exist_ok=True)
  with target.open("wb") as f:
   with gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:z.write(raw)
  manifest.append({"artifact":str(target.relative_to(OUT)),"raw_sha256":hashlib.sha256(raw).hexdigest(),
   "artifact_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"raw_bytes":len(raw)})
(OUT/"manifest.json").write_text(json.dumps({"sessions":sessions,"artifacts":manifest},indent=2)+"\n")
(OUT/"REPORT_CN.md").write_text("""# 配置验证和中断实验记录

这些记录只作诊断，均不并入最终 Stage0 接受结果。

stage0_v1 在取得排他标记时失败，未进入采样。stage0_v2 完成了一个加载、225 个主请求及数值重放；六项最大 A/A 为 1.339%–2.670%。它在主采样结束约 3.55 秒后，因退出中的 SGLang/gloo 线程在 /proc 暂时显示为根 cgroup 而被隔离审计中断，三加载未完成，所以 publication_accepted=false。完整原始样本保留。

修复后按 TID+starttime 保存容器线程来源，只对已有来源的根 cgroup 退出候选做短时复查；未知外部线程、持续存活的根 cgroup 线程、复用的 TID 均不豁免。Docker 内 7 项回归测试通过。stage0_v3未进入采样，因无init容器遗留子进程触发原IPC清理门禁；新容器加入--init回收子进程，镜像与venv不变。最终stage0_v4重新运行三个独立加载，不从中断运行中挑选样本。

restore_smoke_v4因遗留Z状态进程不能迁移到宿主剩余核而停止，恢复完整；终止进程随后单独记录，restore_smoke_v5实际隔离与恢复通过。\n\n中断运行的测量代码版本见 bbe6c2f43e，退出竞态修复起始提交见 04d0dc42ba，完整终止状态处理见同分支后续提交。每次已发生隔离的运行都有恢复记录；restore_smoke_v2 在修改宿主前因父 cgroup 层级不符退出。所有 JSON/JSONL/log/宿主监控无损压缩归档；捕获的 .pt 保留服务器并附已有数值验证收据。
""")
print("DIAGNOSTIC_ARCHIVE",sessions,len(manifest),flush=True)
