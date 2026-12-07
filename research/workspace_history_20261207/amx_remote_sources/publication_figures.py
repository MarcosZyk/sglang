from pathlib import Path
assert Path('/.dockerenv').exists()
p=Path('/workspace/research/kda_system/summarize.py');s=p.read_text().replace("'font.size':9", "'font.size':8.5").replace("figsize=(6.4,3.8)","figsize=(3.45,3.2)").replace("figsize=(9.2,6.2)","figsize=(6.75,4.8)").replace("figsize=(6.4,3.2)","figsize=(6.75,2.8)").replace("figsize=(7.2,3.2)","figsize=(6.75,3.0)").replace("'2 images / 1 stream'", "'2 images/B1'").replace("ax.legend(loc='lower right')", "ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=2,fontsize=7.5,frameon=False)")
s=s.replace("text='/'.join(map(str,c['lengths']))", "ls=c['lengths'];text=(f'{len(ls)}x{ls[0]}' if len(ls)>1 and len(set(ls))==1 else '+'.join(map(str,ls)))")
p.write_text(s)
p=Path('/workspace/paper/main.tex');s=p.read_text()
for name in ['synthetic','ablation']:
 label='\\label{fig:'+name+'}';end=s.index(label)+len(label);start=s.rfind('\\begin{figure}[t]',0,end);stop=s.index('\\end{figure}',end)+len('\\end{figure}');part=s[start:stop].replace('\\begin{figure}[t]','\\begin{figure*}[t]').replace('\\end{figure}','\\end{figure*}');s=s[:start]+part+s[stop:]
p.write_text(s)
