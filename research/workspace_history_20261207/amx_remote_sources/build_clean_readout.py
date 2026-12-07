from pathlib import Path
import json,csv,statistics,datetime
assert Path('/.dockerenv').exists()
R=Path('/workspace/reports/kda_system/clean_diagnosis_20261109');med=statistics.median
m=json.loads((R/'model/analysis.json').read_text());t=json.loads((R/'thread_retry_ldclean/analysis.json').read_text())
w=json.loads((R/'workspace/analysis.json').read_text()) if (R/'workspace/analysis.json').exists() else {}
o=json.loads((R/'output_init/analysis.json').read_text()) if (R/'output_init/analysis.json').exists() else {}
status=json.loads((R/'kernel/kernel_campaign_status.json').read_text())
text=['# 去竞争后的细节与耗时对照','',f"更新 {datetime.datetime.now(datetime.timezone.utc).isoformat()}",'','## 结论与边界','','原完整模型0.974795×仍保留为原始负面观测。本轮在暂停两个重叠的项目备用服务后，完成同一已加载训练模型的45次交叉请求；512/2048/4096输入长度的E2E结果没有一致收益方向，同路径A/A也覆盖几个百分点的波动。这里未重跑原128K及所有并发矩阵，不能把整个旧矩阵改写成正收益或断言其全部差异来自一个进程。','','已直接定位的因素是：旧scheduler的同核竞争；短调用中的OpenMP唤醒/同步与无用workspace初始化；每请求只有32个heads造成的有效任务上限；原packing优化只改善core的一部分，而core又只占完整模型约1.8%–3.1%。Cache容量与associativity本身尚不是已验证的退化原因。','','新的输出页干预与caller-owned buffer复用实验进一步定位了首次触页成本；T4096/H32在32/64/96核的steady-state完整kernel得到约1.6倍收益，首次分配另行披露。详见 [MEMORY_FINDINGS.md](MEMORY_FINDINGS.md)，其中包含反向干预、驻留状态反例与完整毫秒/fault计数。','','## 完整训练模型：同进程交叉对照','','Kimi-Linear-48B-A3B，固定权重、随机种子、64个均匀分布的物理核心；每个case5个时间轮次，baseline_A与baseline_B为完全相同实现。45次输出token严格相同。每轮A/B基线取两个baseline的均值。5轮比值的中位数与逐轮A/A范围如下；原始TTFT/TPOT/E2E毫秒在model_request_latency.csv。','','|输入/输出|TTFT A/B|TPOT A/B|E2E A/B|E2E A/A最小–最大|','|---|---:|---:|---:|---|']
for r in m['model_null_and_effect']:
 v=r['metrics'];aa=v['e2e_ms']['AA_ratios'];text.append(f"|{r['case']}|{v['ttft_ms']['median_AB']:.4f}|{v['tpot_ms']['median_AB']:.4f}|{v['e2e_ms']['median_AB']:.4f}|{min(aa):.4f}–{max(aa):.4f}|")
text+=['','完整forward的排他分区为KDA core、准备工作、其余KDA attention、MoE、其余model；layer/body/model嵌套总计不相加。全部逐轮分区毫秒增减在model/model_stage_contrasts.csv。','','## 线程等待策略：先测无算术对照，再核对真实算子','','32/48/64/80/96核 × default/PASSIVE ×3个新进程，全部通过实际逐worker绑定与数值验证。CPU quota没有新增本地throttle。以下为每进程7窗口中位数，再跨3进程取中位数，单位ms。空dispatch是诊断控制，不是有效KDA输出或贡献加速比。','','|核数|等待策略|空dispatch：无scratch|真实T1 KDA|真实T1024 KDA|真实T4096 KDA|','|---:|---|---:|---:|---:|---:|']
for c in [32,48,64,80,96]:
 for wait in ['default','PASSIVE']:
  rs={r['case']:r for r in m['kernel_contrasts'] if r['cores']==c and r['wait']==wait}
  lat=lambda case,name:med(x['latency_ms'] for x in rs[case]['variants'][name])
  text.append(f"|{c}|{wait}|{lat('dispatch32','g0_s0'):.5f}|{lat('decode_B1','original_base_A'):.5f}|{lat('trained_L1024','original_base_A'):.5f}|{lat('trained_L4096','original_base_A'):.5f}|")
text+=['','空工作控制中，default与PASSIVE只改变新进程的线程等待环境；真实算子也保留相同core/data/状态重置边界。逐次墙钟、进程CPU、switches与原始A/A/A-B均在model/analysis.json。短调用对等待策略的敏感性远大于长序列，不能把这种延迟统一解释成AMX算术或cache容量。','','## 联合墙钟/线程CPU：去掉抢占后哪一阶段改善','','线程CPU时钟记录同一callback执行时间；wall−CPU揭示off-CPU，不能用于推断cache miss。本轮9个新进程、432份profile；条件时钟有可见成本，主要性能结论仍使用clocks-off窗口。聚合CPU阶段是32个并行callback的CPU时间之和，不能读成墙钟延迟。','','|核数|长度|baseline critical CPU ms|critical off-CPU ms|主线程排队ms|incoming CPU改善的配对中位比值|','|---:|---:|---:|---:|---:|---:|']
for c in [32,64,96]:
 for L in [1024,4096]:
  ss=[s for s in t['summary'] if s['cores']==c and s['length']==L and s['flags']==0]
  if not ss:continue
  s=ss[0];p=[p for p in t['cpu_phase_pairs'] if p['cores']==c and p['length']==L];ratio=med(p['phases']['incoming']['ratio'] for p in p);v=s['metrics'];text.append(f"|{c}|{L}|{v['critical_cpu_ms']['median']:.4f}|{v['critical_offcpu_ms']['median']:.4f}|{v['main_runqueue_ms']['median']:.4f}|{ratio:.4f}|")
text+=['','incoming实现从strided gather改为block transpose确实减少该阶段CPU时间；整个算子还承担normalize/zero、系数生成、三角求解、outgoing和调用管理，阶段收益不会等比例变成完整kernel或模型收益。432份联合观测在thread_retry_ldclean/samples.csv。','','最初线程profile启动继承LD_PRELOAD，绑核前检验发现worker都在CPU8，已在计时前拒绝；thread/保留其失败log。显式空preload后的worker绑定和loaded OpenMP库已逐进程记录。45次model及30个kernel/runtime进程本来就显式使用空preload且绑定通过；不受这个新失败启动影响。','','## Workspace与有效任务：单因素干预','','workspace0完整、1短序列精简、2复用完整、3复用精简；value行切分1/2/3/4/8份；grain单独变化。default/PASSIVE分组，各32/64/96核×3个新进程。每个变体都验证fresh及continued state输出严格一致。原始baseline与同源码full控制都保留，不能只对新控制做有利比较。','','|核数|等待|case|进程数|原baseline ms|同源码full ms|cached-full ms|lean ms|parts2 ms|serial ms|','|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in w.get('summary',[]):
 if r['case'] not in ['T1_B1','T16_B1']:continue
 v=r['values'];get=lambda n:v[n]['wall_ms'];text.append(f"|{r['cores']}|{r['wait']}|{r['case']}|{r['processes']}|{get('original_A'):.5f}|{get('source_full'):.5f}|{get('source_cached_full'):.5f}|{get('source_lean'):.5f}|{get('lean_parts2'):.5f}|{get('lean_serial'):.5f}|")
text+=['','精简与复用直接消除setup CPU开销；完整复用保持workspace尺寸，因此可区分allocation/zero-initialization与单纯容量算术。短序列变体存在退化，不能统一启用。value切分增加任务的同时重复normalize；profile中实际callback数、setup/recurrence CPU与caller等待共同揭示收益边界。工作集更小本身不能证明cache更好，也没有证据将所有残余差异归因于L1/L2。详细窗口/所有batch和长度在workspace/latency.csv与REPORT.md。','','## 输出初始化对照','','此组直接复制原核心算术与Scratch，仅比较at::zeros与由producer写入输出的at::empty；无效slot仍产出零输出。包含原A/A与同源码zero A/A，记录minor/major faults。对该因素的最终判断来自此组，不能只用profile allocation时长推断潜在收益。','','|核数|case|原baseline ms|同源码zero ms|producer-write ms|跨进程配对比值|','|---:|---|---:|---:|---:|---|']
for r in o.get('summary',[]):
 v=r['values'];rat=r['contrasts']['source_over_empty']['process_ratios'];text.append(f"|{r['cores']}|{r['case']}|{v['original_A']['wall_ms']:.5f}|{v['source_zero_A']['wall_ms']:.5f}|{v['producer_writes']['wall_ms']:.5f}|{', '.join(f'{x:.3f}' for x in rat)}|")
text+=['','全部campaign的plan/source/binary/model/trace hashes、数值检查、服务暂停/恢复状态与失败前置检查保留在相应目录。主机CPU/kernel/GRUB设置未改；benchmark/build/analysis全部在Docker中运行。']
(R/'READOUT.md').write_text('\n'.join(text)+'\n')
modelstatus=json.loads((R/'model/model_campaign_status.json').read_text())
with (R/'model_request_latency.csv').open('w') as f:
 fields=['case','rep','label','ttft_ms','tpot_ms','e2e_ms','output_sha256'];cw=csv.DictWriter(f,fieldnames=fields);cw.writeheader();cw.writerows({k:r[k] for k in fields} for r in modelstatus['rows'])
validity=dict(original_matrix='Retained; contaminated timing cannot establish architecture efficacy; original128K/concurrency matrix not fully rerun',clean_model_complete=modelstatus['complete'],clean_kernel_complete=status['complete'],thread_complete=t['complete'],workspace_complete=w.get('complete',False),output_init_complete=o.get('complete',False),publication_scope='This is a causal diagnostic campaign, not a claim of complete paper evaluation. Source-copy and conditional profiler changes are exposed with controls; no cache counters inferred.')
(R/'TIMING_VALIDITY.json').write_text(json.dumps(validity,indent=2)+'\n');print('CLEAN READOUT UPDATED',validity)
