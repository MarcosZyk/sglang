from pathlib import Path
import json,csv,statistics,hashlib,datetime
R=Path('/workspace');assert Path('/.dockerenv').exists();D=R/'reports/kda_system/bridge_diagnosis_20261109'
for name,receipt,arms in [('allocator_cliff','cliff',['default','retained']),('allocator_trim','trim',['retained','no_trim'])]:
 O=D/name;plan=json.loads((O/'plan.json').read_text());status=json.loads((O/'status.json').read_text());assert status['complete'];alloc=[];norm=[]
 for m in arms:
  for rep in range(3):
   r=json.loads((O/f'r{rep}_{m}.json').read_text());assert r['complete']
   alloc.extend(dict(rep=rep,allocator=m,**x) for x in r['allocations']);norm.extend(dict(rep=rep,allocator=m,**x) for x in r['norm_rows'])
 for fn,rows in [('allocations.csv',alloc),('norm.csv',norm)]:
  with (O/fn).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=[f'# {name}: 实际allocator行为与耗时对照','', '每arm三个新进程，64均衡核；原始冷/适应阶段保留，下面取最后三个repeat。libc2.43。单buffer allocate+zero的mallinfo2 live/after-free，原norm实际前缀及全部算术。', '', '|arm|dtype|T|allocate+zero ms|faults|新增direct mmap块|free时arena释放bytes|','|---|---|---:|---:|---:|---:|---:|']
 for m in arms:
  for dtype,ts in [('torch.float32',[2047,2048,2049]),('torch.bfloat16',[4095,4096])]:
   for t in ts:
    rows=[x for x in alloc if x['allocator']==m and x['dtype']==dtype and x['tokens']==t and x['repeat']>=3];med=lambda k:statistics.median(x[k] for x in rows);freed=med('arena_freed_bytes') if 'arena_freed_bytes' in rows[0] else None
    lines.append(f"|{m}|{dtype}|{t}|{med('wall_ms'):.6f}|{med('minor_faults'):.0f}|{med('mmap_live_blocks_delta'):.0f}|{freed if freed is not None else '未采集'}|")
 lines+=['','|arm|norm T|原公式 ms|faults|聚合system CPU ms|','|---|---:|---:|---:|---:|']
 for m in arms:
  for t in [2016,2047,2048]:
   rows=[x for x in norm if x['allocator']==m and x['tokens']==t and x['repeat']>=4];med=lambda k:statistics.median(x[k] for x in rows);lines.append(f"|{m}|{t}|{med('wall_ms'):.6f}|{med('minor_faults'):.0f}|{med('system_ms'):.3f}|")
 if name=='allocator_cliff':
  lines+=['','默认配置单buffer在32MiB两侧都能预热复用、无fault。初始16MiB确有direct mmap+1、释放后回到0，证明mallinfo2对direct mmap可观测。因而固定32MiB门槛假设不成立；multi-temporary norm的峰值/释放顺序和allocator历史不能被单buffer模型代替。单独提高mmap阈值使单buffer变为反复fault但direct mmap增量0，不能把这些fault命名为新mmap。']
 else:
  lines+=['','两arm固定同一MALLOC_MMAP_THRESHOLD_=1073741824，仅no_trim增加MALLOC_TRIM_THRESHOLD_=1073741824。在保留默认trim的arm，32MiB allocation从arena获取，free时arena收缩33554432bytes，下一次再fault8160页；no_trim保持arena、不重复触页。原norm算术不变，fault/system CPU随此单因素干预消失。故heap页面回收同样会制造很大开销，显式resident workspace解决调用生命周期问题，不依赖全局malloc tuning。这是受控allocator实验，不是CPU cache miss或旧完整模型0.975的逐项归因。']
 (O/'REPORT.md').write_text('\n'.join(lines)+'\n');assert len(alloc)==324 and len(norm)==126;assert all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in plan['hashes'].items());b=json.loads((D/(receipt+'_service_before.json')).read_text());a=json.loads((D/(receipt+'_service_restoration.json')).read_text());assert all(x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus'] and not y['state']['Paused'] for x,y in zip(b,a));(O/'AUDIT.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),processes=6,allocation_observations=324,norm_observations=126,source_hashes_verified=len(plan['hashes']),service_pids_masks_restored=True,scope=plan['scope']),indent=2)+'\n');print(name,'AUDIT PASS',flush=True)
