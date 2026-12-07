"""Prepare an isolated bridge ablation without changing accepted source/binaries."""
from pathlib import Path
assert Path('/.dockerenv').exists()
R=Path('/workspace/research/kda_system')
def replace(s,old,new):
 assert s.count(old)==1,(old,s.count(old));return s.replace(old,new)
s=(R/'environment_model_runtime.py').read_text()
s=replace(s,'def install():\n import kda_runtime','def install():\n import resident_bridge\n resident_bridge.install()\n import kda_runtime')
s=replace(s,"assert label in ['baseline_A','baseline_B','optimized']","assert label in ['baseline_A','baseline_B','norm','conv','both'];resident_bridge.MODE=label if label in ['norm','conv','both'] else 'off'")
s=replace(s,"kda_runtime.VARIANT='optimized' if label=='optimized' else 'baseline'","kda_runtime.VARIANT='baseline'")
(R/'bridge_model_runtime.py').write_text(s)
s=(R/'matched_negative_campaign.py').read_text().replace('matched_negative_20261109','bridge_model_20261109').replace('matched_model_runtime','bridge_model_runtime').replace('MATCHED NEGATIVE','BRIDGE MODEL')
s=replace(s,"selected=['fixed_length2048_output128_B1','fixed_length2048_output128_B2','fixed_length2048_output128_B4','geometry_image_heavy_p99']","selected=['fixed_length2048_output128_B1','controlled_L4096_O32']")
s=replace(s,"warmups=[dict(case_id='warmup_serial',requests=['controlled_L4096_O32'])]","warmups=[dict(case_id='warmup4096',requests=['controlled_L4096_O32']),dict(case_id='warmup2048',requests=['fixed_length2048_output128_B1_r0'])]")
s=replace(s,"order=[];labels=['baseline_A','baseline_B','optimized']","order=[];labels=['baseline_A','baseline_B','norm','conv','both']")
s=replace(s,'shift=(rep+selected.index(case))%3','shift=(rep+selected.index(case))%len(labels)')
s=replace(s," for rep in range(3):\n  for enabled in ([False,True] if rep%2==0 else [True,False]):overhead.append(dict(case=selected[0],rep=rep,label='baseline_A',profile=enabled))",' # Existing observer A/A retained separately in earlier campaigns; no extra requests here.')
s=replace(s,"R/'research/kda_system/bridge_model_runtime.py',","R/'research/kda_system/bridge_model_runtime.py',R/'research/kda_system/resident_bridge.py',")
s=replace(s,"for c in plan['warmups']+[cases['fixed_length2048_output128_B4']]:\n    status['active']='warmup_'+c['case_id'];save();status['warmups'].append(generate(c,'baseline_A','warmup_'+c['case_id']));save()","for c in plan['warmups']:\n    for label in ['baseline_A','norm','conv','both']:\n     status['active']='warmup_'+c['case_id']+'_'+label;save();status['warmups'].append(generate(c,label,'warmup_'+c['case_id']+'_'+label));save()")
start=s.index("scope='Exact original token IDs,");end=s.index("')\n P.write_text",start)
s=s[:start]+"scope='Complete same-loaded48B-A3B CPU model, original2048/O128 and4096/O32 IDs. Three temporal rotated rounds with baseline_A/B, norm-only resident FP32 intermediates, conv-only resident input/concatenation plus inplace SiLU/direct cast, and both. All branches use the identical old kda_system C32/mode7 core; optimized tune7 is never selected. Fresh outputs remain owned by consumers; bounded three shapes/operator/thread scratch, setup included in warmup and retained. No allocator threshold change; paused standby services and cleared preload. Complete request, forward, conv/norm/core and caller/fault resources recorded. Output IDs must agree; this is a bridge-cost repair/ablation, not evidence that KDA core alone yields the model gain. Single loaded-model campaign, not multi-server reproduction.'"+s[end+1:]
(R/'bridge_model_campaign.py').write_text(s)
print('ISOLATED BRIDGE MODEL SOURCES PREPARED')
