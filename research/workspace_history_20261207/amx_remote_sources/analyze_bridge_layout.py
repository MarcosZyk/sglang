from pathlib import Path
import json,statistics,csv,hashlib,datetime
R=Path('/workspace');assert Path('/.dockerenv').exists();D=R/'reports/kda_system/bridge_diagnosis_20261109';O=D/'layout';plan=json.loads((O/'plan.json').read_text());s=json.loads((O/'status.json').read_text());assert s['complete'];rows=[];cells=[]
for p in sorted(O.glob('c*_r*.json')):
 r=json.loads(p.read_text());assert r['complete'] and all(all(c.values()) for c in r['checks'].values())
 for w in r['rows']:
  base=statistics.mean(w['variants'][n]['wall_ms'] for n in ['original_A','original_B']);cm=statistics.mean(w['variants'][n]['wall_ms'] for n in ['combined_CM_A','combined_CM_B']);tm=statistics.mean(w['variants'][n]['wall_ms'] for n in ['combined_TM_A','combined_TM_B']);cells.append(dict(cores=r['cores'],rep=r['rep'],window=w['round'],baseline_ms=base,CM_ms=cm,TM_ms=tm,baseline_over_CM=base/cm,TM_over_CM=tm/cm))
  for n,v in w['variants'].items():rows.append(dict(cores=r['cores'],rep=r['rep'],window=w['round'],variant=n,**v))
with (O/'windows.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (O/'paired.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(cells[0]));w.writeheader();w.writerows(cells)
lines=['# 卷积输入布局的单因素反向对照','', '|cores|原ms|CM combined ms|TM combined ms|原/CM配对中位数|TM/CM配对中位数|','|---|---:|---:|---:|---:|---:|']
for c in [32,48,64,80,96]:
 rs=[r for r in cells if r['cores']==c];med=lambda k:statistics.median(r[k] for r in rs);lines.append(f'|{c}|{med("baseline_ms"):.3f}|{med("CM_ms"):.3f}|{med("TM_ms"):.3f}|{med("baseline_over_CM"):.3f}|{med("TM_over_CM"):.3f}|')
trace=json.loads((O/'c64_r0.json').read_text())['backend_traces'];lines+=['','ATen profiler在计时窗口之后执行，下面是路径/分配证据，不能作为未插桩timing的替代。']
for name,events in trace.items():
 selected=[e for e in events if any(k in e['name'] for k in ['contiguous','clone','copy_','mkldnn_convolution'])];lines+=['',name+': '+json.dumps(selected,ensure_ascii=False)]
lines+=['','所有路径都有原A/A、CM A/A、TM A/A；fresh和continued的输出/state严格相同。resident conversion/concatenation、inplace SiLU/direct BF16 output等操作都相同，只改变extended输入stride。原始窗口有fault/system CPU/runqueue；trace辨别隐式复制来源。这里修复的是新候选的布局选择，旧KDA core没有该conv布局变化，不能追溯为原0.975根因。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n');assert all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in plan['hashes'].items());before=json.loads((D/'layout_service_before.json').read_text());after=json.loads((D/'layout_service_restoration.json').read_text());assert all(a['state']['Pid']==b['state']['Pid'] and a['cpus']==b['cpus'] and not b['state']['Paused'] for a,b in zip(before,after));assert len(rows)==15*9*6
(O/'AUDIT.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),processes=15,windows=len(rows),source_hashes_verified=len(plan['hashes']),service_pids_masks_restored=True),indent=2)+'\n');print('\n'.join(lines),flush=True)
