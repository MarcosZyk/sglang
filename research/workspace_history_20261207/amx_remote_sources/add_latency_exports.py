"""One-time migration: make absolute latency the primary evaluation quantity."""
from pathlib import Path
assert Path('/.dockerenv').exists()
root=Path('/workspace');p=root/'research/kda_system/system_evaluation.py';s=p.read_text()
s=s.replace("'core_speedup': core[0] / variant(c, h, case, rep, 'default', 'core_policy'),", "'core_speedup': core[0] / variant(c, h, case, rep, 'default', 'core_policy'),\n            'core_policy_ms': variant(c, h, case, rep, 'default', 'core_policy'),\n            'core_controls_ms': core[0], 'core_control_winner': core[1],")
# The main scaling figure now has raw-latency curves plus exact aggregate values.
a=s.index('# Q3: one denominator');b=s.index('# Q4:',a)
s=s[:a]+'''# Q3: absolute latency first; per-case controls and aggregate values are explicit.
scaling=[]
for h in heads:
    for label,baseline in [('Direct64 (ours)',None),('AMX-Mat-best','outgoing_AMX_Mat_best'),('CPU envelope','outgoing_CPU_envelope')]:
        for c in cores:
            val=gm([med([best(c,h,case,rep,baseline)[0] if baseline else variant(c,h,case,rep,'default','direct64') for rep in range(3)]) for case in cases])
            scaling.append({'cores':c,'heads':h,'method':label,'latency_gm_ms':val})
fig,axes=plt.subplots(1,3,figsize=(7.05,2.35),gridspec_kw={'width_ratios':[1,1,1.02]})
for ax,case,title in zip(axes[:2],['large_observation','four_requests'],['(a) One image: B1, T1024','(b) Four requests: B4, T256 each']):
    for label,baseline,color,marker in [('Direct64',None,colors['Direct'],'o'),('AMX-Mat-best','outgoing_AMX_Mat_best',colors['AMX'],'s'),('CPU envelope','outgoing_CPU_envelope','#555555','^')]:
        ys=[];lo=[];hi=[]
        for c in cores:
            ts=[best(c,96,case,rep,baseline)[0] if baseline else variant(c,96,case,rep,'default','direct64') for rep in range(3)]
            ys.append(med(ts));lo.append(med(ts)-min(ts));hi.append(max(ts)-med(ts))
        ax.errorbar(cores,ys,yerr=[lo,hi],marker=marker,color=color,linewidth=.9,markersize=3,elinewidth=.45,capsize=1,label=label)
    ax.set_title(title,fontsize=7.5);ax.set_xticks(cores);ax.set_xlabel('Physical cores');ax.grid(axis='y',alpha=.25)
    ax.set_ylim(bottom=0);ax.tick_params(labelsize=7)
axes[0].set_ylabel('Outgoing latency (ms)')
axes[0].legend(frameon=False,fontsize=6,loc='lower left')
axes[2].axis('off');axes[2].set_title('(c) All seven images: latency GM (ms)',fontsize=7.5)
cell=[]
for c in cores:
    values=[next(z['latency_gm_ms'] for z in scaling if z['heads']==96 and z['cores']==c and z['method']==name) for name in ['Direct64 (ours)','AMX-Mat-best','CPU envelope']]
    cell.append([str(c)]+[f'{v:.3f}' for v in values])
tab=axes[2].table(cellText=cell,colLabels=['Cores','Direct64','AMX-Mat','CPU'],loc='center',cellLoc='center',colWidths=[.21,.27,.27,.25])
tab.auto_set_font_size(False);tab.set_fontsize(7);tab.scale(1,1.38)
for (i,j),cellobj in tab.get_celld().items():
    cellobj.set_edgecolor('#dddddd');cellobj.set_linewidth(.4)
    if i==0:cellobj.set_facecolor('#eeeeee')
fig.tight_layout(pad=.45,w_pad=.6);save(fig,'evaluation_scaling')
# Full head-grid absolute-latency curves are retained in the appendix.
fig,axes=plt.subplots(2,2,figsize=(6.7,4.5))
for ax,h in zip(axes.flat,heads):
    for label,color,marker in [('Direct64 (ours)',colors['Direct'],'o'),('AMX-Mat-best',colors['AMX'],'s'),('CPU envelope','#555555','^')]:
        ys=[next(z['latency_gm_ms'] for z in scaling if z['heads']==h and z['cores']==c and z['method']==label) for c in cores]
        ax.plot(cores,ys,label=label,color=color,marker=marker,markersize=3,linewidth=.9)
    ax.set_title(f'H={h}; all seven images');ax.set_xticks(cores);ax.set_xlabel('Physical cores');ax.set_ylabel('Outgoing latency GM (ms)');ax.grid(axis='y',alpha=.25);ax.set_ylim(bottom=0)
axes[0,0].legend(frameon=False,fontsize=6.5);fig.tight_layout(pad=.7);save(fig,'evaluation_heads_latency')
'''+s[b:]
# Preserve supplementary phase plot but replace its ratio panel with measured layer latency.
a=s.index("    ys = [z['speedup'] for z in selected]");b=s.index("profile_rows=[]",a)
s=s[:a]+'''    for method,linestyle in [('policy_ms','-'),('best_control_ms','--')]:
        samples=[[v[method] for v in z['replicates']] for z in selected]
        ys=[med(v) for v in samples];lo=[med(v)-min(v) for v in samples];hi=[max(v)-med(v) for v in samples]
        axes[0].errorbar(cores,ys,yerr=[lo,hi],marker=marker,color=color,linestyle=linestyle,linewidth=.8,markersize=3,elinewidth=.45,capsize=1,label=label+(' (policy)' if method=='policy_ms' else ' (control)'))
axes[0].set_xticks(cores);axes[0].set_ylabel('Complete-layer latency (ms)');axes[0].set_xlabel('Physical cores')
axes[0].set_title('(a) Trained layer: solid policy, dashed best control')
axes[0].legend(ncol=2,frameon=False,fontsize=5.5,loc='upper left');axes[0].grid(axis='y',alpha=.25);axes[0].set_ylim(bottom=0)
'''+s[b:]
# Replace the ratio-only transfer table with paired measured latencies.
a=s.index("transfer=[r'\\begin{table}[t]'");b=s.index("full=[",a)
s=s[:a]+'''transfer=[r'\\begin{table}[t]',r'\\centering\\small',r'\\caption{Measured latency GMs (ms), H=96. KDA: seven primary images. Layer: three prespecified images. Each cell reports candidate / fastest declared control; lower is better. Core and layer controls have different explicitly defined memberships.}',r'\\label{tab:transfer}',r'\\begin{tabular}{rrr}\\toprule',r'Cores & Complete KDA (ms) & Trained layer (ms)\\\\\\midrule']
transfer_latency=[]
for c in cores:
    selected=[z for z in rows if z['cores']==c and z['heads']==96 and z['case'] in cases]
    corecand=gm([med([v['core_policy_ms'] for v in z['replicates']]) for z in selected])
    corectrl=gm([med([v['core_controls_ms'] for v in z['replicates']]) for z in selected])
    lr=[z for z in summary['complete_layer_rows'] if z['cores']==c and z['case']!='replayed_decode_b4']
    layercand=gm([med([v['policy_ms'] for v in z['replicates']]) for z in lr])
    layerctrl=gm([med([v['best_control_ms'] for v in z['replicates']]) for z in lr])
    transfer_latency.append({'cores':c,'core_policy_gm_ms':corecand,'core_controls_gm_ms':corectrl,'layer_policy_gm_ms':layercand,'layer_controls_gm_ms':layerctrl})
    transfer.append(f'{c} & {corecand:.3f} / {corectrl:.3f} & {layercand:.1f} / {layerctrl:.1f}'+r'\\\\')
transfer += [r'\\bottomrule\\end{tabular}',r'\\end{table}']
(g/'evaluation_transfer.tex').write_text('\\n'.join(transfer)+'\\n')
# Exact per-case median latency tables complement the original timing-window export.
latency_tables=[]
for H in heads:
    latency_tables += [r'\\subsection{Outgoing update: local heads $H='+str(H)+r'$}',r'\\begin{center}\\small',r'\\begin{tabular}{lrrrrr}\\toprule',r'Workload & 32 cores & 48 cores & 64 cores & 80 cores & 96 cores\\\\\\midrule']
    for case,label in zip(cases,plain):
        cells=[]
        for c in cores:
            direct=med([variant(c,H,case,rep,'default','direct64') for rep in range(3)])
            control=med([best(c,H,case,rep,'outgoing_CPU_envelope')[0] for rep in range(3)])
            cells.append(f'{direct:.3f} / {control:.3f}')
        latency_tables.append(label+' & '+' & '.join(cells)+r'\\\\')
    latency_tables += [r'\\bottomrule\\end{tabular}\\end{center}']
latency_tables += [r'\\subsection{Complete trained layer: all measured workloads}',r'\\begin{center}\\small',r'\\begin{tabular}{lrrrrr}\\toprule',r'Workload & 32 cores & 48 cores & 64 cores & 80 cores & 96 cores\\\\\\midrule']
for case,label in [('chat_square','Square'),('large_observation','Large observation'),('ragged_batch','Ragged'),('replayed_decode_b4','Retained-state B4 replay'),('four_requests','Four requests (posthoc)')]:
    cells=[]
    for c in cores:
        z=next(z for z in summary['complete_layer_rows']+summary['positive_layer_rows'] if z['cores']==c and z['case']==case)
        ca=med([v['policy_ms'] for v in z['replicates']]);co=med([v['best_control_ms'] for v in z['replicates']]);cells.append(f'{ca:.2f} / {co:.2f}')
    latency_tables.append(label+' & '+' & '.join(cells)+r'\\\\')
latency_tables += [r'\\bottomrule\\end{tabular}\\end{center}']
(g/'evaluation_latency_tables.tex').write_text('\\n'.join(latency_tables)+'\\n')
# Export each ORIGINAL timed window, not windows reconstructed from a median.
raw_count=0;median_count=0
with (r/'primary_latency_windows.csv').open('w',newline='') as wf,(r/'primary_latency_medians.csv').open('w',newline='') as mf:
    ww=csv.writer(wf);mw=csv.writer(mf)
    prefix=['campaign','source','case','cores','heads','rep','isa','variant']
    ww.writerow(prefix+['window_index','latency_ms']);mw.writerow(prefix+['median_ms','min_window_ms','max_window_ms'])
    path_groups=[]
    for dirname,campaign in [('head_shape','primary_operator'),('complete_layer','primary_layer'),('complete_layer/positive','posthoc_layer'),('complete_layer/c64_confirm','posthoc_matched_C64_layer')]:
        planpath=r/dirname/'plan.json';plan=load(planpath)
        path_groups.extend((root/cmd['output'],campaign) for cmd in plan['commands'])
    for path,campaign in path_groups:
        raw=load(path)
        for row in raw['rows']:
            for name,t in row['variants'].items():
                ident=[campaign,str(path.relative_to(root)),row['case'],raw['cores'],row.get('heads',96),raw['rep'],raw.get('isa','default'),name]
                mw.writerow(ident+[t['median_ms'],min(t['windows_ms']),max(t['windows_ms'])]);median_count+=1
                for win,value in enumerate(t['windows_ms']):ww.writerow(ident+[win,value]);raw_count+=1
'''+s[b:]
s=s.replace("'single_process_layer_phase_shares':profile_rows", "'transfer_latency':transfer_latency,'raw_latency_export':{'windows':raw_count,'medians':median_count,'window_csv':'reports/kda_system/primary_latency_windows.csv','median_csv':'reports/kda_system/primary_latency_medians.csv'},\n    'single_process_layer_phase_shares':profile_rows")
s=s.replace("'evaluation_layer_phases','evaluation_layer']", "'evaluation_layer_phases','evaluation_layer','evaluation_heads_latency']")
s=s.replace("'same_AMX_speedup','CPU_speedup','core_speedup'])", "'same_AMX_speedup','CPU_speedup','core_speedup','core_policy_ms','core_controls_ms','core_control_winner'])")
s=s.replace("z['same_amx_speedup'],z['cpu_speedup'],z['core_speedup']])", "z['same_amx_speedup'],z['cpu_speedup'],z['core_speedup'],z['core_policy_ms'],z['core_controls_ms'],z['core_control_winner']])")
s=s.replace("'Primary figures hold H=96/32 cores", "'Every original timing window is exported in [primary_latency_windows.csv](primary_latency_windows.csv), and exact per-process medians in [primary_latency_medians.csv](primary_latency_medians.csv). Both core and complete-layer latencies include candidate/control milliseconds; no speedup is used to reconstruct them. The primary scaling figure leads with absolute latency and includes numeric values for all five core counts.',\n'Primary figures hold H=96/32 cores")
p.write_text(s)
print('ABSOLUTE LATENCY EXPORTS AND FIGURES MIGRATED')
