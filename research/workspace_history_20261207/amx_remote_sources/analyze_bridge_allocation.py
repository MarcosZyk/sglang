from pathlib import Path
import json,csv,statistics,hashlib,datetime,math
R=Path('/workspace');assert Path('/.dockerenv').exists();D=R/'reports/kda_system/bridge_diagnosis_20261109';O=D/'allocation';plan=json.loads((O/'plan.json').read_text());status=json.loads((O/'status.json').read_text());raw=[];process=[]
for p in sorted(O.glob('c*_r*_*.json')):
 rec=json.loads(p.read_text())
 if not rec.get('complete'):continue
 for row in rec['rows']:
  groups={}
  for w in row['windows']:
   base=statistics.mean(w['variants'][k]['wall_ms'] for k in ['original_A','original_B'])
   for name,stats in w['variants'].items():
    raw.append(dict(cores=rec['cores'],rep=rec['rep'],allocator=rec['allocator'],operator=row['operator'],tokens=row['tokens'],window=w['round'],variant=name,ratio=base/stats['wall_ms'],**stats));groups.setdefault(name,[]).append(dict(ratio=base/stats['wall_ms'],**stats))
  for name,stats in groups.items():
   process.append(dict(cores=rec['cores'],rep=rec['rep'],allocator=rec['allocator'],operator=row['operator'],tokens=row['tokens'],variant=name,workspace_setup_ms=row['workspace_setup_ms'],workspace_bytes=row['workspace_bytes'],**{k:statistics.median(s[k] for s in stats) for k in stats[0]}))
def export(name,rows):
 if not rows:return
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
export('windows.csv',raw);export('process_medians.csv',process)
lines=['# 完整模型实际输入：CPU兼容路径的内存干预','',f"完成进程{len(status['finished'])}/{len(plan['order'])}；complete={status['complete']}。实际第一层2048输入捕获，256取同一前缀；旧KDA binary完全不变。",'', '所有默认/retained进程执行完全相同的源代码；唯一allocator干预为MALLOC_MMAP_THRESHOLD_=1073741824。该设置在新进程启动前生效，不改变host。驻留workspace的setup和额外字节独立列在process_medians.csv，正常返回的BF16输出仍每次新建，未缩减输出所有权。跨进程allocator对照不同于同进程A/A，保留三进程和全部窗口，不把单进程最快值写成结论。','']
summary=[]
for op,variant in [('conv','combined'),('norm','resident_workspace')]:
 lines += [f'## {op}: 默认allocator，原实现与workspace/layout候选','', '|cores|T|原实现 ms|候选 ms|配对比值中位数|原faults|候选faults|','|---|---:|---:|---:|---:|---:|---:|']
 for c in plan['cores']:
  for t in plan['lengths']:
   base=[x for x in process if x['cores']==c and x['tokens']==t and x['operator']==op and x['allocator']=='default' and x['variant'] in ['original_A','original_B']];cand=[x for x in process if x['cores']==c and x['tokens']==t and x['operator']==op and x['allocator']=='default' and x['variant']==variant]
   if not base or not cand:continue
   b=statistics.median(x['wall_ms'] for x in base);v=statistics.median(x['wall_ms'] for x in cand);ratio=statistics.median(x['ratio'] for x in cand);bf=statistics.median(x['minor_faults'] for x in base);vf=statistics.median(x['minor_faults'] for x in cand)
   lines.append(f'|{c}|{t}|{b:.3f}|{v:.3f}|{ratio:.3f}|{bf:.0f}|{vf:.0f}|');summary.append(dict(operator=op,variant=variant,cores=c,tokens=t,baseline_ms=b,candidate_ms=v,ratio=ratio,baseline_faults=bf,candidate_faults=vf))
lines += ['','## 只改变allocator，原算术/原布局/原函数均保持一致','', '|operator|cores|T|default ms|retained ms|default/retained|default faults|retained faults|','|---|---:|---:|---:|---:|---:|---:|---:|']
for op in ['conv','norm']:
 for c in plan['cores']:
  for t in plan['lengths']:
   arms={m:[x for x in process if x['cores']==c and x['tokens']==t and x['operator']==op and x['allocator']==m and x['variant'] in ['original_A','original_B']] for m in plan['allocators']}
   if not all(arms.values()):continue
   b,v=[statistics.median(x['wall_ms'] for x in arms[m]) for m in plan['allocators']];bf,vf=[statistics.median(x['minor_faults'] for x in arms[m]) for m in plan['allocators']];lines.append(f'|{op}|{c}|{t}|{b:.3f}|{v:.3f}|{b/v:.3f}|{bf:.0f}|{vf:.0f}|')
lines += ['','这一实验定位共享bridge的成本来源，并不是旧0.974795×的逐请求因果重建。单次完整模型capturing运行不提供性能结论；阶段时钟probe与不插桩的paired operator窗口也保持各自边界。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n');(O/'analysis.json').write_text(json.dumps(dict(complete=status['complete'],processes=len(status['finished']),summary=summary),indent=2)+'\n')
if status['complete']:
 assert all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in plan['hashes'].items())
 assert len(status['finished'])==30 and len(raw)==30*2*7*(8+4)
 before=json.loads((D/'allocation_service_before.json').read_text());after=json.loads((D/'allocation_service_restoration.json').read_text());assert all(a['state']['Pid']==b['state']['Pid'] and a['cpus']==b['cpus'] and not b['state']['Paused'] for a,b in zip(before,after))
 (O/'AUDIT.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_hashes_verified=len(plan['hashes']),processes=30,operator_rows=len(process),windows=len(raw),service_pids_masks_restored=True,scope=plan['scope']),indent=2)+'\n')
print('\n'.join(lines),flush=True)
