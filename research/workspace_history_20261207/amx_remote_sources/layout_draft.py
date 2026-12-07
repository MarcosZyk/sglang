from pathlib import Path
import sys
assert Path('/.dockerenv').exists()
sys.path.insert(0,'/workspace/.cache/research_py')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('/workspace/paper/generated');p.mkdir(exist_ok=True)
if not (p/'macros.tex').exists():
 names=['NativeUpdateRange','NativeCoreRange','NativeUpdateGM','NativeCoreGM','NativeUpdatePass','NativeRobustPass','LayoutNativeGM','NativeOutputError','NativeStateError','NativeProjectedError','HistoryError','GemmPeak']
 (p/'macros.tex').write_text('\n'.join('\\newcommand{\\'+name+'}{pending}' for name in names)+'\n')
 for name in ['native_speedup','synthetic_speedup','ablation']:
  fig,ax=plt.subplots(figsize=(6.4,3.8));ax.axis('off');ax.text(.5,.5,'Measurements in progress\nLayout draft only',ha='center');fig.savefig(p/(name+'.pdf'));plt.close(fig)
 (p/'native_table.tex').write_text('\\begin{table}[t]\\caption{Native timing table: measurements in progress.}\\label{tab:native}\\centering Pending\\end{table}\n')
 (p/'full_tables.tex').write_text('Measurements in progress.\n')
