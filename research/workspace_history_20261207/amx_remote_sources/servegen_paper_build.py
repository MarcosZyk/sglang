"""Compact academic transfer supplement; never publish incomplete measurements."""
from pathlib import Path
import csv,hashlib,json,math,os,statistics,subprocess,sys
assert Path('/.dockerenv').exists()
from servegen_scope import SCOPE,SCOPE_SHA256,case_ids
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation';PAPER=ROOT/'paper'
summary=json.loads((OUT/'summary.json').read_text())
assert summary['complete'] and summary['compact_scope_sha256']==SCOPE_SHA256,'Required selected-case repetitions must complete first'
def read(name):
 with (OUT/name).open() as f:return list(csv.DictReader(f))
def med(values):return statistics.median(float(x) for x in values)
def gm(values):return math.exp(statistics.mean(math.log(float(x)) for x in values))
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%')
kernels=read('kernel_relative_speedup.csv');layers=read('layer_relative_speedup.csv');grids=read('grid_relative_speedup.csv')
rawkernel=read('kernel_absolute_latency.csv');rawlayer=read('layer_raw_latency.csv')
cohorts=read('a3b/cohort_raw_latency.csv');absolute=read('a3b/absolute_latency.csv')
a3bplan=json.loads((OUT/'a3b/plan.json').read_text());a3bsummary=json.loads((OUT/'a3b/summary.json').read_text())
assert all(z['status']=='confirmed' for z in kernels+layers+grids)
def model_ratio(stage,cores,name,metric,throughput=False):
 by_variant={}
 for variant in ['baseline','optimized']:
  selected=[z for z in cohorts if z['stage']==stage and int(z['cores'])==cores and z['case']==name and z['variant']==variant]
  assert {int(z['rep']) for z in selected}=={0,1,2},(stage,cores,name,variant)
  by_variant[variant]={rep:med(z[metric] for z in selected if int(z['rep'])==rep and z[metric]!='') for rep in range(3)}
 vals=[by_variant['baseline'][r]/by_variant['optimized'][r] for r in range(3)]
 if throughput:vals=[1/v for v in vals]
 return dict(speedup=med(vals),process_min=min(vals),process_max=max(vals))
def ratio_text(z):return f'{float(z["speedup"]):.3f}'+r'$\times$'
# Every main case contributes to reported aggregates, including unplotted provenance cases.
mainmetrics={metric:[model_ratio('main',64,c['case_id'],metric)['speedup'] for c in a3bplan['cases']] for metric in ['ttft_ms_p50','tpot_ms_p50','e2e_ms_p50']}
sys.path.insert(0,str(ROOT/'.cache/research_py'))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':7.1,'axes.labelsize':7.1,'axes.titlesize':7.3,'legend.fontsize':6.1,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
blue='#28668c';orange='#c77738'
def decorate(ax):
 ax.axhline(1,color='#858585',linewidth=.6,linestyle='--');ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.set_ylabel('Baseline / optimized time')
def model_curve(ax,names,xlabels,stage='main',cores=64):
 for metric,color,label in [('ttft_ms_p50',blue,'TTFT'),('e2e_ms_p50',orange,'E2E')]:
  points=[model_ratio(stage,cores,n,metric) for n in names]
  ax.errorbar(range(len(points)),[z['speedup'] for z in points],yerr=[[z['speedup']-z['process_min'] for z in points],[z['process_max']-z['speedup'] for z in points]],color=color,marker='o',markersize=3,linewidth=.9,elinewidth=.5,capsize=1,label=label)
 ax.set_xticks(range(len(names)),xlabels);decorate(ax);ax.legend(frameon=False)
fig,axes=plt.subplots(1,3,figsize=(7.0,1.85))
model_curve(axes[0],['controlled_L4096_O512','controlled_L16384_O512','controlled_L131072_O512'],['4K','16K','128K']);axes[0].set_title('(a) Input length');axes[0].set_xlabel('Text tokens; 512 output')
model_curve(axes[1],[f'fixed_length2048_output128_B{B}' for B in [1,2,4,8]],['1','2','4','8']);axes[1].set_title('(b) Offered request count');axes[1].set_xlabel('Requests; each 2048/128')
model_curve(axes[2],[f'controlled_L4096_O{O}' for O in [32,512,1024]],['32','512','1024']);axes[2].set_title('(c) Output length');axes[2].set_xlabel('Output tokens; 4096 input')
fig.tight_layout(pad=.35,w_pad=.6);fig.savefig(OUT/'a3b/compact_model_geometry.pdf',bbox_inches='tight',pad_inches=.025);fig.savefig(OUT/'a3b/compact_model_geometry.png',bbox_inches='tight',pad_inches=.025,dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(7.0,1.8))
for ax,name,title in zip(axes,a3bplan['scaling_cases'],['Four offered 2048/128 requests','One 4096/512 request']):
 for metric,color,label in [('ttft_ms_p50',blue,'TTFT'),('e2e_ms_p50',orange,'E2E')]:
  points=[model_ratio('main' if P==64 else 'scaling',P,name,metric) for P in SCOPE['cores']]
  ax.errorbar(SCOPE['cores'],[z['speedup'] for z in points],yerr=[[z['speedup']-z['process_min'] for z in points],[z['process_max']-z['speedup'] for z in points]],color=color,marker='o',markersize=3,linewidth=.9,elinewidth=.5,capsize=1,label=label)
 ax.set_xticks(SCOPE['cores']);ax.set_title(title);ax.set_xlabel('Physical cores');decorate(ax);ax.legend(frameon=False)
fig.tight_layout(pad=.35);fig.savefig(OUT/'a3b/compact_model_scaling.pdf',bbox_inches='tight',pad_inches=.025);plt.close(fig)
tex=[r'\subsection{Kernel benchmarking}',r'The selected sequence geometries test current-call length, fixed aggregate work and local head count (Figure~\ref{fig:sg-geometry}). All ratios are paired within a process repetition. The geometry panels use one fixed outgoing baseline. Complete-core transfer is reported separately below, preserving its own timing boundary.',r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{../reports/servegen_evaluation/compact_servegen_kernel.pdf}',r'\caption{Sequence-geometry transfer at64 cores. Conventional-lean/paired outgoing update, both at C64/value128. Complete-core comparisons are reported separately. Error bars retain the three-process range.}\label{fig:sg-geometry}\end{figure*}']
for boundary,label in [('complete_core','complete core'),('fixed_outgoing','fixed outgoing'),('matched_model_outgoing','matched frozen-configuration outgoing')]:
 vals=[float(z['speedup']) for z in kernels if z['boundary']==boundary]
 tex.append(f'Across all {len(vals)} selected shape/core settings, {label} achieves {gm(vals):.3f}'+r'$\times$ GM, with range '+f'{min(vals):.3f}--{max(vals):.3f}'+r'$\times$ and '+str(sum(v<1 for v in vals))+r' regressions.')
tex += [r'\paragraph{Stronger configuration control.} Figure~\ref{fig:sg-grid} compares fixed and frozen-model execution with the best measured conventional-lean choice over all16 configurations. All four structural cases and five core budgets contribute to the aggregate. The empirical minimum is a reference envelope; the policy is not refit on these timings.',r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{../reports/servegen_evaluation/compact_servegen_grid.pdf}',r'\caption{Strong-control transfer on two structural cases. Baseline is the fastest measured lean configuration. Both fixed and frozen-model mistakes remain visible. All four cases remain in the reported aggregate and artifact.}\label{fig:sg-grid}\end{figure*}']
for variant in ['fixed_paired','frozen_model']:
 vals=[float(z['speedup']) for z in grids if z['optimized']==variant]
 tex.append(esc(variant)+f' obtains {gm(vals):.3f}'+r'$\times$ GM over the grid envelope, spanning '+f'{min(vals):.3f}--{max(vals):.3f}'+r'$\times$.')
tex += [r'\subsection{Transfer to trained decoder layers}',r'Only the complete KDA core changes within the native K3 layer. Table~\ref{tab:sg-layer} reports the relative layer benefit; vision construction is outside this timing boundary. This measures transfer rather than extrapolating an outgoing speedup across the model.',r'\begin{table}[t]\centering\small',r'\caption{Native trained K3 layer speedup. The three singles and one ragged group are input-fidelity checks; provenance labels are not a modality-specific kernel axis.}\label{tab:sg-layer}',r'\begin{tabular}{@{}lrrr@{}}\toprule Input &32 cores&64 cores&96 cores\\\midrule']
for name,label in [('text_heavy_p90','Text-origin single'),('image_heavy_p90','Image-origin single'),('mixed_p90','Mixed-origin single'),('three_modalities_B3','Heterogeneous B3')]:
 zs=[next(z for z in layers if z['case']==name and int(z['cores'])==P) for P in [32,64,96]]
 tex.append(label+' & '+' & '.join(ratio_text(z) for z in zs)+r'\\')
tex += [r'\bottomrule\end{tabular}\end{table}',r'The artifact retains all five core budgets, native lengths and sequential phase measurements. Small or negative layer gains are retained; the operator and layer optimizations use different scopes.']
tex += [r'\subsection{Complete-model serving}',f'Across the fixed21-case64-core main campaign, TTFT, TPOT and response speedups are {gm(mainmetrics["ttft_ms_p50"]):.3f}, {gm(mainmetrics["tpot_ms_p50"]):.3f} and {gm(mainmetrics["e2e_ms_p50"]):.3f}'+r'$\times$ GM respectively. These aggregates include every case, while Figure~\ref{fig:sg-model} groups controlled workloads by input length, request count and output budget.',r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{../reports/servegen_evaluation/a3b/compact_model_geometry.pdf}',r'\caption{Complete A3B TEXT serving at64 cores. Every curve compares the same checkpoint and scheduler, changing only KDA core. Error bars show three fresh-server paired ratios. These are controlled text geometries, including128K stress.}\label{fig:sg-model}\end{figure*}',r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{../reports/servegen_evaluation/a3b/compact_model_scaling.pdf}',r'\caption{Complete-model relative benefit over all five core budgets on two fixed shapes. Offered request count does not assert scheduler batch membership.}\end{figure*}']
tex += [r'\paragraph{Arrival pressure.} All variants reuse the same frozen arrival schedule. Scheduled response includes sender jitter, while throughput includes the complete drain. Table~\ref{tab:sg-arrivals} keeps regressions and the small-window tail interpretation.',r'\begin{table}[t]\centering\small',r'\caption{Open-loop TEXT serving ratios: baseline/optimized latency, optimized/baseline throughput. Each cell pairs three32-request windows.}\label{tab:sg-arrivals}',r'\begin{tabular}{@{}rrrr@{}}\toprule Load &Response p50&p95&Throughput\\\midrule']
for load in [.5,1,2]:
 name=f'arrivals_load{load}'
 zs=[model_ratio('arrivals',64,name,m,t) for m,t in [('scheduled_e2e_ms_p50',False),('scheduled_e2e_ms_p95',False),('completed_qps',True)]]
 tex.append(f'{load:.1f} & '+' & '.join(ratio_text(z) for z in zs)+r'\\')
tex += [r'\bottomrule\end{tabular}\end{table}',r'\subsection{Numerical and execution validation}',f'The campaign records {a3bsummary["paired_output_checks"]} paired generated-output checks and {a3bsummary["output_divergences"]} token-ID divergences. Actual output budgets, state and native-layer numerical checks accompany execution receipts. Greedy agreement and forced continuation do not establish task quality. Complete A3B TEXT inference and native K3 layer execution are the two integration boundaries; no complete K3 VLM response or production SLO is inferred.']
(PAPER/'generated/servegen_results.tex').write_text('\n'.join(tex)+'\n')
# Only three absolute execution-scale rows; every raw value stays in CSV.
scale=[r'\section{Execution Scale and Artifact}',r'\begin{table}[h]\centering\small',r'\caption{Actual execution medians, ms, at64 cores. These values document the scale of the declared boundaries, rather than constitute optimization claims.}',r'\begin{tabular}{@{}lrr@{}}\toprule Boundary &Baseline&Optimized\\\midrule']
for name,label,source,variants in [('fixed_total4096_B1','Outgoing L4096',rawkernel,['out_lean64','out_paired64'])]:
 vals=[float(next(z for z in source if z['case']==name and z['cores']=='64' and z['variant']==v)['latency_ms']) for v in variants]
 scale.append(label+' & '+' & '.join(f'{v:.3f}' for v in vals)+r'\\')
vals=[]
for v in ['baseline','optimized']:
 zs=[z for z in rawlayer if z['case']=='mixed_p90' and z['cores']=='64' and z['variant']==v]
 vals.append(med(med(z['latency_ms'] for z in zs if z['rep']==str(rep)) for rep in range(3)))
scale.append('Native mixed K3 layer & '+' & '.join(f'{v:.3f}' for v in vals)+r'\\')
vals=[float(next(z for z in absolute if z['stage']=='main' and z['case']=='controlled_L4096_O512' and z['cores']=='64' and z['variant']==v)['e2e_ms_p50']) for v in ['baseline','optimized']]
scale.append('A3B4096/512 response & '+' & '.join(f'{v:.3f}' for v in vals)+r'\\')
scale += [r'\bottomrule\end{tabular}\end{table}',r'The unchanged source plan, compact structural scope, all raw JSON windows, CSVs, policy/configuration receipts, launches and numerical checks remain in the artifact. Historical extra rows do not enter compact figures. The small absolute table is not an end-to-end estimate of the larger VLM.']
(PAPER/'generated/servegen_scale.tex').write_text('\n'.join(scale)+'\n')
doc=r'''\documentclass{article}
\usepackage{microtype,graphicx,booktabs,amsmath,amssymb,hyperref,placeins}
\usepackage[preprint]{icml2026}
\makeatletter
\gdef\icmlcorrespondingauthor@text{the project maintainers (contact omitted in this supplement)}
\renewcommand{\Notice@String}{Working evaluation supplement. Official ICML2026 style.}
\makeatother
\icmltitlerunning{ServeGen Evaluation of AMX KDA}
\begin{document}
\twocolumn[
\icmltitle{Sequence-Geometry Evaluation of AMX KDA}
\begin{icmlauthorlist}\icmlauthor{Anonymous Authors}{anonymous}\end{icmlauthorlist}
\icmlaffiliation{anonymous}{Working research evaluation}
\vskip0.3in]
\printAffiliationsAndNotice{}
\input{servegen_evaluation.source}
\input{generated/servegen_results}
\FloatBarrier
\bibliography{servegen_references}
\bibliographystyle{icml2026}
\newpage\appendix\onecolumn
\input{generated/servegen_scale}
\end{document}
'''
(PAPER/'servegen_evaluation.tex').write_text(doc)
env=os.environ.copy();env['LD_PRELOAD']='';env['TEXINPUTS']=str(PAPER/'style')+':';env['BSTINPUTS']=str(PAPER/'style')+':'
commands=[['pdflatex','-interaction=nonstopmode','-halt-on-error','servegen_evaluation.tex'],['bibtex','servegen_evaluation'],['pdflatex','-interaction=nonstopmode','-halt-on-error','servegen_evaluation.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','servegen_evaluation.tex']]
with (OUT/'paper_build.log').open('w') as f:
 for cmd in commands:subprocess.run(cmd,cwd=PAPER,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
pdf=PAPER/'servegen_evaluation.pdf'
(OUT/'paper_build.json').write_text(json.dumps(dict(complete=True,pdf=str(pdf.relative_to(ROOT)),sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),summary_sha256=hashlib.sha256((OUT/'summary.json').read_bytes()).hexdigest(),compact_scope_sha256=SCOPE_SHA256,scope='Confirmed structural subset and full A3B campaign. Ratios lead; three absolute execution-scale rows; raw data preserved. Main manuscript not automatically replaced.'),indent=2)+'\n')
print('BUILT',pdf,flush=True)
