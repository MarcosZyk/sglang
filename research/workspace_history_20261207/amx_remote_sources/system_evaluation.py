"""Build question-oriented evaluation figures from existing raw observations.

No benchmarks run here. Exact baseline memberships and each process's selected
control are exported; figure labels never silently change a timing boundary.
"""
from pathlib import Path
import csv, hashlib, json, math, statistics, sys

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
r = root / 'reports/kda_system'
g = root / 'paper/generated'
summary = json.loads((r / 'balanced_summary.json').read_text())
assert summary['complete']
inputs = {}
def load(path):
    inputs[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    value = json.loads(path.read_text())
    assert value['complete']
    return value

def gm(values):
    return math.exp(statistics.mean(math.log(v) for v in values))

def med(values):
    return statistics.median(values)

cases = ['chat_square', 'chat_document', 'large_observation', 'panorama',
         'two_images_one_request', 'ragged_batch', 'four_requests']
labels = ['Square\nB1, T256', 'Document\nB1, T384', 'Large image\nB1, T1024',
          'Panorama\nB1, T768', 'Two images\nB1, T512', 'Ragged\nB2, T448',
          'Four requests\nB4, T1024']
cores = [32, 48, 64, 80, 96]
heads = [12, 24, 48, 96]
runs = {}
for c in cores:
    for rep in range(3):
        for isa in ['default', 'avx512']:
            x = load(r / 'head_shape' / f'c{c}_{isa}_r{rep}.json')
            runs[c, rep, isa] = {(v['case'], v['heads']): v for v in x['rows']}

baseline_sets = {
    'outgoing_AMX_Mat_best': ['default:materialized16', 'default:materialized32', 'default:materialized64'],
    'outgoing_FP32_best': ['default:fp32_16', 'default:fp32_32', 'default:fp32_64'],
    'outgoing_AVX_BF16_best': [f'avx512:{n}{c}' for n in ['materialized', 'direct'] for c in [16, 32, 64]],
    'outgoing_SIMD': ['default:simd'],
    'core_controls_C32': ['default:core_materialized', 'default:core_simd', 'avx512:core_materialized', 'avx512:core_policy'],
    'layer_controls': ['default:materialized16', 'default:materialized32', 'default:materialized64', 'default:simd'],
}
baseline_sets['outgoing_CPU_envelope'] = sum([baseline_sets[k] for k in
    ['outgoing_AMX_Mat_best', 'outgoing_FP32_best', 'outgoing_AVX_BF16_best', 'outgoing_SIMD']], [])
assert len(baseline_sets['outgoing_CPU_envelope']) == 13

def variant(c, h, case, rep, isa, name):
    return runs[c, rep, isa][case, h]['variants'][name]['median_ms']

def best(c, h, case, rep, baseline):
    choices = []
    for item in baseline_sets[baseline]:
        isa, name = item.split(':')
        choices.append((variant(c, h, case, rep, isa, name), item))
    return min(choices)

rows = []
for old in summary['head_shape_rows']:
    c, h, case = old['cores'], old['heads'], old['case']
    reps = []
    for rep in range(3):
        direct = variant(c, h, case, rep, 'default', 'direct64')
        controls = {name: best(c, h, case, rep, name) for name in baseline_sets if name.startswith('outgoing_')}
        core = best(c, h, case, rep, 'core_controls_C32')
        v = {
            'rep': rep, 'direct64_ms': direct,
            'controls': {name: {'ms': time, 'winner': winner} for name, (time, winner) in controls.items()},
            'same_amx_speedup': controls['outgoing_AMX_Mat_best'][0] / direct,
            'cpu_speedup': controls['outgoing_CPU_envelope'][0] / direct,
            'core_speedup': core[0] / variant(c, h, case, rep, 'default', 'core_policy'),
            'core_policy_ms': variant(c, h, case, rep, 'default', 'core_policy'),
            'core_controls_ms': core[0], 'core_control_winner': core[1],
        }
        for key in ['same_amx_speedup', 'cpu_speedup', 'core_speedup']:
            assert math.isclose(v[key], old['replicates'][rep][key], rel_tol=1e-12), (case, c, h, key)
        reps.append(v)
    rows.append({'case': case, 'cores': c, 'heads': h, 'lengths': old['lengths'], 'replicates': reps})

sys.path.insert(0, str(root / '.cache/research_py'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9,
                     'legend.fontsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
colors = {'SIMD': '#888888', 'FP32': '#bc8d3b', 'AVX': '#8662a9', 'AMX': '#df8954', 'Direct': '#2475a8'}

def save(fig, name):
    fig.savefig(g / (name + '.pdf'), bbox_inches='tight', pad_inches=0.035)
    fig.savefig(r / 'pdf_review' / (name + '.png'), dpi=160, bbox_inches='tight', pad_inches=0.035)
    plt.close(fig)

(r / 'pdf_review').mkdir(exist_ok=True)
# Q1: absolute latency, identical outgoing-stage boundary for every bar.
fig, ax = plt.subplots(figsize=(7.05, 2.65))
methods = [
    ('SIMD', 'outgoing_SIMD', colors['SIMD'], ''),
    ('FP32-best', 'outgoing_FP32_best', colors['FP32'], '//'),
    ('AVX-BF16-best', 'outgoing_AVX_BF16_best', colors['AVX'], '..'),
    ('AMX-Mat-best', 'outgoing_AMX_Mat_best', colors['AMX'], '\\\\'),
    ('Direct64 (ours)', None, colors['Direct'], ''),
]
x = np.arange(len(cases))
width = .145
kernel_plot = []
for i, (label, baseline, color, hatch) in enumerate(methods):
    values, lo, hi = [], [], []
    for case in cases:
        times = [best(32, 96, case, rep, baseline)[0] if baseline else
                 variant(32, 96, case, rep, 'default', 'direct64') for rep in range(3)]
        values.append(med(times)); lo.append(med(times) - min(times)); hi.append(max(times) - med(times))
        kernel_plot.append({'case': case, 'method': label, 'median_ms': med(times), 'process_ms': times})
    ax.bar(x + (i - 2) * width, values, width, color=color, hatch=hatch, label=label,
           edgecolor='white', linewidth=.4, zorder=3)
    ax.errorbar(x + (i - 2) * width, values, yerr=[lo, hi], fmt='none', ecolor='#303030',
                elinewidth=.6, capsize=1.5, zorder=4)
ax.set_xticks(x, labels, fontsize=7)
ax.set_yscale('log')
ax.set_ylabel('State-update latency (ms)')
ax.set_title('All seven image workloads: 96 local heads, 32 balanced cores')
ax.grid(axis='y', alpha=.25, zorder=0)
ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.03), ncol=5, frameon=False)
ax.set_ylim(.35, 8)
ax.set_yticks([.5,1,2,4,8], ['0.5','1','2','4','8'])
fig.subplots_adjust(left=.09, right=.995, bottom=.23, top=.84)
save(fig, 'evaluation_kernel')
# Q2: exact C64 2x2 comparison, no per-shape chunk selection.
fig, ax = plt.subplots(figsize=(3.4, 2.25))
case = 'four_requests'; h = 96; c = 32
ablation = []
for i, (name, color, hatch) in enumerate([('materialized64', colors['AMX'], '//'), ('direct64', colors['Direct'], '')]):
    vals, lo, hi = [], [], []
    for isa in ['avx512', 'default']:
        times = [variant(c, h, case, rep, isa, name) for rep in range(3)]
        vals.append(med(times)); lo.append(med(times)-min(times)); hi.append(max(times)-med(times))
        ablation.append({'isa': isa, 'variant': name, 'process_ms': times, 'median_ms': med(times)})
    ax.bar(np.arange(2) + (i-.5)*.30, vals, .30, color=color, hatch=hatch,
           label='Mat64' if i==0 else 'Direct64 (ours)', zorder=3)
    ax.errorbar(np.arange(2) + (i-.5)*.30, vals, yerr=[lo, hi], fmt='none', ecolor='black', capsize=2, elinewidth=.8)
ax.set_xticks([0,1], ['AVX-512 BF16\n(AMX disabled)', 'AMX enabled'])
ax.set_ylabel('Outgoing-state latency (ms)')
ax.set_ylim(bottom=0, top=ax.get_ylim()[1]*1.22)
ax.grid(axis='y', alpha=.25, zorder=0)
ax.legend(loc='upper right', frameon=False)
fig.tight_layout(pad=.4)
save(fig, 'evaluation_ablation')
# Q3: absolute latency first; per-case controls and aggregate values are explicit.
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
# Q4: primary full-layer workloads only. Posthoc follow-up stays in appendix.
fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.4), gridspec_kw={'height_ratios':[1.55,1]})
for case, label, color, marker in [('chat_square','Square: B1, T256',colors['Direct'],'o'),
        ('large_observation','Large: B1, T1024',colors['AMX'],'s'),
        ('ragged_batch','Ragged: B2, T448',colors['AVX'],'^')]:
    selected = [next(z for z in summary['complete_layer_rows'] if z['case']==case and z['cores']==c) for c in cores]
    for method,linestyle in [('policy_ms','-'),('best_control_ms','--')]:
        samples=[[v[method] for v in z['replicates']] for z in selected]
        ys=[med(v) for v in samples];lo=[med(v)-min(v) for v in samples];hi=[max(v)-med(v) for v in samples]
        axes[0].errorbar(cores,ys,yerr=[lo,hi],marker=marker,color=color,linestyle=linestyle,linewidth=.8,markersize=3,elinewidth=.45,capsize=1,label=label if method=='policy_ms' else '_nolegend_')
axes[0].set_xticks(cores);axes[0].set_ylabel('Complete-layer latency (ms)');axes[0].set_xlabel('Physical cores')
axes[0].set_title('(a) Trained layer: solid policy, dashed best control')
axes[0].legend(ncol=1,frameon=False,fontsize=6.5,loc='upper left');axes[0].grid(axis='y',alpha=.25);axes[0].set_ylim(0,axes[0].get_ylim()[1]*1.25)
profile_rows=[]
for c in [32,96]:
    p=load(r/'complete_layer'/f'profile_c{c}.json')
    z=next(t for t in p['rows'] if t['case']=='large_observation')
    keys=['input_norm_QKV_conv_gates_ms','KDA_core_ms','output_norm_projection_residual_MLP_ms']
    # Each sequential diagnostic window sums exactly; average shares, not a sum of component medians.
    fractions=[statistics.mean(w[key]/w['whole_split_layer_ms'] for w in z['windows']) for key in keys]
    assert math.isclose(sum(fractions),1,abs_tol=1e-12)
    profile_rows.append({'cores':c,'fractions':dict(zip(keys,fractions)), 'windows':7,'processes':1})
left=np.zeros(2)
for i,(label,color,hatch) in enumerate([('Input preparation','#888888',''),('KDA core',colors['Direct'],'//'),('Output / residual / MLP',colors['AMX'],'')]):
    values=np.array([list(z['fractions'].values())[i]*100 for z in profile_rows])
    axes[1].barh([0,1],values,left=left,color=color,hatch=hatch,height=.42,label=label)
    if i==1:
        for j,(v,l) in enumerate(zip(values,left)):
            axes[1].annotate(f'KDA {v:.1f}%',(l+v/2,j),xytext=(l+v/2,j+.35),ha='center',fontsize=6.5)
    left+=values
axes[1].set_yticks([0,1],['32 cores','96 cores'])
axes[1].set_xlim(0,100)
axes[1].set_ylim(-.38,1.65)
axes[1].set_xlabel('Mean split-layer wall time (%)')
axes[1].set_title('(b) Why transfer is small: large image, T1024')
for j in [0,1]:
    axes[1].text(3,j,'Input',va='center',fontsize=6.5)
    axes[1].text(62,j,'Output / residual / MLP',ha='center',va='center',fontsize=6.5)
fig.subplots_adjust(left=.17,right=.99,top=.94,bottom=.12,hspace=.72)
save(fig, 'evaluation_layer')
# Compact main-text diagnostic; individual full-layer curves are retained in the appendix.
fig, ax = plt.subplots(figsize=(3.4, 1.55))
left = np.zeros(2)
for i, color in enumerate(['#888888', colors['Direct'], colors['AMX']]):
    values = np.array([list(z['fractions'].values())[i] * 100 for z in profile_rows])
    ax.barh([0, 1], values, left=left, color=color, height=.40)
    if i == 1:
        for j, (v, l) in enumerate(zip(values, left)):
            ax.annotate(f'KDA {v:.1f}%', (l+v/2, j), xytext=(l+v/2, j+.32), ha='center', fontsize=6.5)
    left += values
for j in [0, 1]:
    ax.text(3, j, 'Input', va='center', fontsize=6.5)
    ax.text(62, j, 'Output / residual / MLP', ha='center', va='center', fontsize=6.5)
ax.set_yticks([0, 1], ['32 cores', '96 cores'])
ax.set_ylim(-.38, 1.6)
ax.set_xlim(0, 100)
ax.set_xlabel('Mean split-layer wall time (%)')
ax.set_title('Complete layer: large image, T1024')
fig.tight_layout(pad=.35)
save(fig, 'evaluation_layer_phases')

# Explicit setup tables and appendix aggregation, with stable terminology.
workload=['\\begin{table}[t]','\\centering\\small',
'\\caption{Image-conditioned workloads. $T$ lists tokens per live stream; $B$ is the number of independent requests. The same seven cases form every primary head/core aggregate.}',
'\\label{tab:workloads}','\\begin{tabular}{llr}\\toprule','Workload & $T$ per stream & $B$\\\\\\midrule']
plain=['Square image','Document image','Large observation','Panoramic image','Two images, one request','Ragged image requests','Four image requests']
for case,label in zip(cases,plain):
    row=runs[32,0,'default'][case,96]
    workload.append(label+' & '+','.join(map(str,row['lengths']))+' & '+str(row['batch'])+r'\\')
workload += [r'\midrule',r'Retained-state replay & 1,1,1,1 & 4\\',r'\bottomrule\end{tabular}',r'\end{table}']
(g/'evaluation_workloads.tex').write_text('\n'.join(workload)+'\n')
transfer=[r'\begin{table}[t]',r'\centering\small',r'\caption{Measured latency GMs (ms), H=96. KDA: seven primary images. Layer: three prespecified images. Each cell reports candidate / fastest declared control; lower is better. Latencies aggregate independent process medians; paired speedup statistics need not equal their quotient.}',r'\label{tab:transfer}',r'\begin{tabular}{rrr}\toprule',r'Cores & Complete KDA (ms) & Trained layer (ms)\\\midrule']
transfer_latency=[]
for c in cores:
    selected=[z for z in rows if z['cores']==c and z['heads']==96 and z['case'] in cases]
    corecand=gm([med([v['core_policy_ms'] for v in z['replicates']]) for z in selected])
    corectrl=gm([med([v['core_controls_ms'] for v in z['replicates']]) for z in selected])
    lr=[z for z in summary['complete_layer_rows'] if z['cores']==c and z['case']!='replayed_decode_b4']
    layercand=gm([med([v['policy_ms'] for v in z['replicates']]) for z in lr])
    layerctrl=gm([med([v['best_control_ms'] for v in z['replicates']]) for z in lr])
    transfer_latency.append({'cores':c,'core_policy_gm_ms':corecand,'core_controls_gm_ms':corectrl,'layer_policy_gm_ms':layercand,'layer_controls_gm_ms':layerctrl})
    transfer.append(f'{c} & {corecand:.3f} / {corectrl:.3f} & {layercand:.1f} / {layerctrl:.1f}'+r'\\')
transfer += [r'\bottomrule\end{tabular}',r'\end{table}']
(g/'evaluation_transfer.tex').write_text('\n'.join(transfer)+'\n')
# Exact per-case median latency tables complement the original timing-window export.
latency_tables=[]
for H in heads:
    latency_tables += [r'\subsection{Outgoing update: local heads $H='+str(H)+r'$}',r'\begin{center}\small',r'\begin{tabular}{lrrrrr}\toprule',r'Workload & 32 cores & 48 cores & 64 cores & 80 cores & 96 cores\\\midrule']
    for case,label in zip(cases,plain):
        cells=[]
        for c in cores:
            direct=med([variant(c,H,case,rep,'default','direct64') for rep in range(3)])
            control=med([best(c,H,case,rep,'outgoing_CPU_envelope')[0] for rep in range(3)])
            cells.append(f'{direct:.3f} / {control:.3f}')
        latency_tables.append(label+' & '+' & '.join(cells)+r'\\')
    latency_tables += [r'\bottomrule\end{tabular}\end{center}']
latency_tables += [r'\subsection{Complete trained layer: all measured workloads}',r'\begin{center}\small',r'\begin{tabular}{lrrrrr}\toprule',r'Workload & 32 cores & 48 cores & 64 cores & 80 cores & 96 cores\\\midrule']
for case,label in [('chat_square','Square'),('large_observation','Large observation'),('ragged_batch','Ragged'),('replayed_decode_b4','Retained-state B4 replay'),('four_requests','Four requests (posthoc)')]:
    cells=[]
    for c in cores:
        z=next(z for z in summary['complete_layer_rows']+summary['positive_layer_rows'] if z['cores']==c and z['case']==case)
        ca=med([v['policy_ms'] for v in z['replicates']]);co=med([v['best_control_ms'] for v in z['replicates']]);cells.append(f'{ca:.2f} / {co:.2f}')
    latency_tables.append(label+' & '+' & '.join(cells)+r'\\')
latency_tables += [r'\bottomrule\end{tabular}\end{center}']
(g/'evaluation_latency_tables.tex').write_text('\n'.join(latency_tables)+'\n')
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
full=[r'\begin{center}\small',r'\begin{tabular}{rrrrrr}\toprule',r'Cores & Local heads & Outgoing/AMX-Mat-best & Outgoing/CPU envelope & KDA core & Robust CPU wins / 7\\\midrule']
for z in summary['head_shape_aggregates']:
    full.append(f'{z["cores"]} & {z["heads"]} & {z["same_amx_speedup_gm"]:.3f} & {z["cpu_speedup_gm"]:.3f} & {z["core_speedup_gm"]:.3f} & {z["cpu_robust_passes"]}'+r'\\')
full += [r'\bottomrule\end{tabular}\end{center}']
(g/'evaluation_full_aggregates.tex').write_text('\n'.join(full)+'\n')

native=[z for z in summary['head_shape_rows'] if z['case'] in cases]
samewins=sum(z['all_three_same_amx_ge130'] for z in native)
cpuwins=sum(z['all_three_cpu_ge130'] for z in native)
peak=max(native,key=lambda z:z['same_amx_speedup'])
layer=[z['speedup'] for z in summary['complete_layer_rows'] if z['case']!='replayed_decode_b4']
corevalues=[z['core_speedup'] for z in native]
replacements={
    'SAME_ROBUST':str(samewins),'CPU_ROBUST':str(cpuwins),
    'SAME_PEAK':f'{peak["same_amx_speedup"]:.2f}',
    'CPU_PEAK':f'{max(z["cpu_speedup"] for z in native):.2f}',
    'SAME_MIN':f'{min(z["same_amx_speedup"] for z in native):.2f}',
    'CPU_MIN':f'{min(z["cpu_speedup"] for z in native):.2f}',
    'CORE_MIN':f'{min(corevalues):.2f}','CORE_MAX':f'{max(corevalues):.2f}',
    'LAYER_MIN':f'{min(layer):.2f}','LAYER_MAX':f'{max(layer):.2f}',
    'FOLLOWUP_MIN':f'{min(z["speedup"] for z in summary["positive_layer_rows"]):.2f}',
    'FOLLOWUP_MAX':f'{max(z["speedup"] for z in summary["positive_layer_rows"]):.2f}',
    'C64_MIN':f'{min(z["speedup"] for z in summary["c64_layer_confirmation"]):.2f}',
    'C64_MAX':f'{max(z["speedup"] for z in summary["c64_layer_confirmation"]):.2f}',
}
diag_summary=load(r/'scaling_diagnostic/summary.json')
lat=lambda c,name:next(z['latency_gm_ms'] for z in scaling if z['heads']==96 and z['cores']==c and z['method']==name)
prod=lambda c:sum(next(z['phase_us_per_task'] for z in diag_summary['phase_rows'] if z['case']=='four_requests' and z['heads']==96 and z['cores']==c and z['isa']=='default' and z['mode']=='direct64')[key] for key in ['weighted_scan','delta_pack'])
replacements.update({'OUT_GM32':f'{lat(32,"Direct64 (ours)"):.3f}','OUT_GM96':f'{lat(96,"Direct64 (ours)"):.3f}',
    'CPU_GM32':f'{lat(32,"CPU envelope"):.3f}','CPU_GM96':f'{lat(96,"CPU envelope"):.3f}',
    'OUT_REDUCTION':f'{100*(1-lat(96,"Direct64 (ours)")/lat(32,"Direct64 (ours)")):.1f}',
    'CPU_REDUCTION':f'{100*(1-lat(96,"CPU envelope")/lat(32,"CPU envelope")):.1f}',
    'CPU_GM_RATIOS':'/'.join(f'{next(z["cpu_speedup_gm"] for z in summary["head_shape_aggregates"] if z["heads"]==96 and z["cores"]==c):.3f}' for c in cores),
    'PRODUCER32':f'{prod(32):.1f}','PRODUCER96':f'{prod(96):.1f}',
    'LAYER_GM32':f'{next(z["layer_policy_gm_ms"] for z in transfer_latency if z["cores"]==32):.1f}',
    'LAYER_GM96':f'{next(z["layer_policy_gm_ms"] for z in transfer_latency if z["cores"]==96):.1f}'})
for name in ['abstract','evaluation_results']:
    template=(root/'paper'/f'{name}.source.tex').read_text()
    for key,value in replacements.items():
        template=template.replace('@@'+key+'@@',value)
    assert '@@' not in template
    (g/f'{name}.tex').write_text(template)

manifest={'complete':True,'new_benchmarks':False,'baseline_sets':baseline_sets,'input_hashes':inputs,
    'rows':rows,'kernel_figure':kernel_plot,'fixed_chunk_ablation':ablation,'latency_scaling':scaling,
    'transfer_latency':transfer_latency,'raw_latency_export':{'windows':raw_count,'medians':median_count,'window_csv':'reports/kda_system/primary_latency_windows.csv','median_csv':'reports/kda_system/primary_latency_medians.csv'},
    'single_process_layer_phase_shares':profile_rows,'counts':{'native_cells':140,'same_amx_robust':samewins,'cpu_robust':cpuwins},
    'aggregation':'Cell speedup = median of 3 process ratios, each based on 7 timing-window medians. Aggregate speedup = GM of cell speedups. Absolute latency = median of 3 process medians; aggregate absolute latency = GM over cases. Error bars = observed process range, never confidence intervals.',
    'candidate':'Outgoing fixed direct C64; core/layer fixed C32 above length 16, SIMD otherwise. Baseline best choices are measured envelopes, not deployed adaptive policies.',
    'figures':['evaluation_kernel','evaluation_ablation','evaluation_scaling','evaluation_layer_phases','evaluation_layer','evaluation_heads_latency']}
(r/'system_evaluation.json').write_text(json.dumps(manifest,indent=2)+'\n')
with (r/'system_evaluation_cells.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['case','cores','heads','rep','direct64_ms','AMX_Mat_best_ms','AMX_Mat_winner','CPU_envelope_ms','CPU_winner','same_AMX_speedup','CPU_speedup','core_speedup','core_policy_ms','core_controls_ms','core_control_winner'])
    for row in rows:
        for z in row['replicates']:
            amx=z['controls']['outgoing_AMX_Mat_best'];cpu=z['controls']['outgoing_CPU_envelope']
            writer.writerow([row['case'],row['cores'],row['heads'],z['rep'],z['direct64_ms'],amx['ms'],amx['winner'],cpu['ms'],cpu['winner'],z['same_amx_speedup'],z['cpu_speedup'],z['core_speedup'],z['core_policy_ms'],z['core_controls_ms'],z['core_control_winner']])
report=['# Evaluation reading guide','',
'The paper answers five questions, with one named timing boundary and denominator for each comparison. All figures are regenerated from existing raw observations; no new benchmark result is introduced.','',
'| Question | Boundary | Candidate | Control / figure |','|---|---|---|---|',
'| Q1: Does the outgoing kernel outperform CPU alternatives? | Outgoing state update only | Direct64 | Absolute latency by five named method families; CPU envelope is the fastest of all 13 tested controls |',
'| Q2: Is the redesign useful beyond enabling AMX? | Same outgoing update, fixed C64 | Direct64 | 2x2 Mat64/Direct64 × AMX/AVX-512 BF16 |',
'| Q3: Where does the benefit hold? | Outgoing update | Direct64 | Absolute latency curves plus all five numeric core budgets; per-head/case tables and complementary speedup statistics over all 140 cells |',
'| Q4: Does the benefit transfer? | Complete KDA core; separately complete trained layer0 | Fixed C32/SIMD policy | Core-controls and Layer-controls explicitly listed; primary layer inputs separated from posthoc follow-up |',
'| Q5: Are state semantics and numerical behavior preserved? | Outputs, selected states, continuation | Same implementation | Independent oracle and installed ordinary wrapper; quality/SLO are unmeasured |','',
'## Baseline memberships','']
for name, members in baseline_sets.items():
    report.append('- **'+name+'**: '+', '.join(members))
report += ['',manifest['aggregation'],'',
'**Measured conclusion:** '+str(samewins)+'/140 native cells pass 1.30× in all three processes versus AMX-Mat-best; '+str(cpuwins)+'/140 pass versus the CPU envelope. Complete-layer transfer does not reach 1.30×. The fixed-C64 ablation bundles operand construction and state orientation; it does not independently isolate every fusion step or hardware bottleneck.','',
'Every original timing window is exported in [primary_latency_windows.csv](primary_latency_windows.csv), and exact per-process medians in [primary_latency_medians.csv](primary_latency_medians.csv). Both core and complete-layer latencies include candidate/control milliseconds; no speedup is used to reconstruct them. The primary scaling figure leads with absolute latency and includes numeric values for all five core counts.',
'Primary figures hold H=96/32 cores for the seven-workload latency comparison. This choice uses the model’s native head count. The full grid, all regressions, and per-process selected baselines are in [system_evaluation_cells.csv](system_evaluation_cells.csv) and [system_evaluation.json](system_evaluation.json).']
(r/'EVALUATION_GUIDE.md').write_text('\n'.join(report)+'\n')
print('SYSTEM EVALUATION GENERATED: 160 cells / 480 process ratios verified against balanced summary; no new timings')
