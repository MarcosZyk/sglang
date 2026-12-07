"""Integrate GPU/AMX mechanism models into canonical manuscript sources."""
from pathlib import Path
assert Path('/.dockerenv').exists()
root=Path('/workspace');paper=root/'paper';p=paper/'main.source.tex';s=p.read_text()
if '\\input{mechanism_model.source}' in s:
    print('Models already integrated; preserving canonical manuscript.');raise SystemExit(0)
backup=root/'reports/kda_system/mechanism_model';backup.mkdir(exist_ok=True)
(backup/'main_before_models.tex').write_text(s)
(backup/'abstract_before_models.tex').write_text((paper/'abstract.source.tex').read_text())
start=s.index('For a chunk of $m\\le C$ tokens, define')
end=s.index('\\subsection{Serving contract and image geometry}',start)
chunk=s[start:end].replace('\\label{eq:update}','\\label{eq:update-derived}')
(paper/'mechanism_chunk_derivation.source.tex').write_text(chunk)
short=r'''For a chunk of $m\le C$ tokens, let $\Delta\in\mathbb R^{m\times D_v}$ contain the feedback deltas obtained from the established causal solve, $d=\prod_{u=0}^{m-1}\alpha_u$, and $W_j=k_j\odot\prod_{u=j+1}^{m-1}\alpha_u$. The outgoing state is
\begin{equation}\label{eq:update}
 S_{\rm out}=S_{\rm in}\operatorname{diag}(d)+\Delta^\top W.
\end{equation}
Delta rows are not arbitrary value rows. The full triangular/output equations and derivation appear in \cref{sec:model-chunk-identity}. We preserve this algorithm while modeling its hardware execution.

'''
s=s[:start]+short+s[end:]
start=s.index('\\section{AMX Characterization and Design}')
end=s.index('\\section{Implementation}',start)
s=s[:start]+'\\input{mechanism_model.source}\n\n'+s[end:]
s=s.replace('\\input{generated/architecture_macros}','\\input{generated/architecture_macros}\n\\input{generated/mechanism_model_macros}',1)
s=s.replace('Fused Operand Construction for Visual Observation Bursts','Operand and State Interfaces for Visual Observation Bursts',1)
old=r'''\emph{How should channelwise decay, packed-operand construction and persistent-state updates be organized to exploit AMX on image-token bursts?} We focus on KDA's outgoing-state product, which combines each delta write with a key weighted by the subsequent channelwise decays. Our reverse scan writes the final BF16 packed operand directly and accumulates into indexed canonical FP32 state. The design removes particular weighted-matrix and state-orientation materializations. It preserves the established KDA equation; it introduces no new attention mechanism or state quantizer.'''
new=r'''\emph{How should channelwise decay, packed operands and persistent-state interfaces be organized to exploit AMX on image-token bursts?} We model a GPU mapping around cooperative tiles and residency, and an AMX CPU mapping around host operand production, state lifetime and finite task supply. Their different cost terms motivate direct packed construction and canonical accumulation, while predicting incoming-gather and chunk-size tradeoffs. The design preserves the KDA equation; it introduces no new attention mechanism or state quantizer.'''
assert s.count(old)==1;s=s.replace(old,new)
old=r'''We provide an AMX-specific operand-production implementation, an ordinary SGLang state-pool adapter, and a controlled evaluation that separates hardware enablement from the representation redesign.'''
new=r'''We provide separate GPU/AMX mechanism models, an operand/state-interface implementation, and controlled checks that separate hardware enablement from representation choices. A fresh same-direction ablation finds that weighted-key fusion alone is modest; the combined path includes delta preparation and state/matrix orientation.'''
assert s.count(old)==1;s=s.replace(old,new)
s=s.replace('the contribution is the channelwise KDA producer\'s concrete AMX operand construction and its measured scope.','the contribution is the modeled channelwise KDA operand/state interface and its measured scope.',1)
s=s.replace('\\appendix\n\\onecolumn','\\appendix\n\\onecolumn\n\\input{mechanism_model_details.source}',1)
old=r'''The implementation supports further study of recurrent VLM operators on AMX. Serving validation remains open.'''
new=r'''Separate execution models expose layout, chunk and task-supply tradeoffs. A same-direction control bounds the contribution of weighted-key fusion. Complete serving validation remains open.'''
assert s.count(old)==1;s=s.replace(old,new)
old=r'''The intervention here is the reverse channelwise producer that constructs AMX operands for indexed FP32 outgoing accumulation.'''
new=r'''The intervention here is the channelwise producer/state interface modeled for indexed FP32 outgoing accumulation. NSA co-designs a sparse algorithm and hardware execution; FSA changes an existing algorithm's batching and analyzes its new gather/reduction costs \cite{nsa,fsa}. Our models likewise distinguish mathematical work from execution interfaces, while targeting recurrent KDA rather than sparse softmax.'''
assert s.count(old)==1;s=s.replace(old,new)
p.write_text(s)
abstract=r'''Vision language models turn images into token sequences that must be processed before a response begins. Recent hybrid models use recurrent attention to compress part of their history into a matrix state. Intel Advanced Matrix Extensions (AMX) offer CPU matrix compute, but the same attention equation has different execution costs on GPUs and CPUs. We study Kimi Delta Attention (KDA), used in Kimi K3, through two mechanism models: cooperative GPU tiles with residency/layout costs, and AMX CPU operand production with state lifetime and finite task supply. The models motivate jointly organizing channelwise decay, BF16 packed operands and FP32 state updates, and expose chunk-size and incoming-gather tradeoffs. Our outgoing kernel constructs packed weighted keys directly and accumulates into indexed canonical state. Seven trained image workloads span four local head counts and five balanced 32--96-core allocations. The combined outgoing path reaches @@SAME_PEAK@@$\times$ over tuned materialized AMX and @@CPU_PEAK@@$\times$ over a prespecified 13-control CPU envelope; @@CPU_ROBUST@@/140 cases exceed 1.30$\times$ in all process replicates. A new same-direction control shows that weighted-key fusion alone contributes modestly. Complete trained-layer ratios are @@LAYER_MIN@@--@@LAYER_MAX@@$\times$. The analysis and measurements identify a conditional operand/state-interface opportunity, with explicit limits on complete-layer transfer.
'''
(paper/'abstract.source.tex').write_text(abstract)
bib=paper/'references.bib';text=bib.read_text()
if '{fsa,' not in text:
    text+=r'''
@inproceedings{fsa,
  title={FSA: An Alternative Efficient Implementation of Native Sparse Attention Kernel},
  author={Yan, Ran and Jiang, Youhe and Chen, Zhuoming and Mai, Haohui and Chen, Beidi and Yuan, Binhang},
  booktitle={International Conference on Learning Representations},
  year={2026},
  url={https://proceedings.iclr.cc/paper_files/paper/2026/file/428ceef2cd8a53add7213e04d1746479-Paper-Conference.pdf}
}
'''
if '{nsa,' not in text:
    text+=r'''
@article{nsa,
  title={Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention},
  author={Yuan, Jingyang and Gao, Huazuo and Dai, Damai and Luo, Junyu and Zhao, Liang and Zhang, Zhengyan and Xie, Zhenda and others},
  journal={arXiv preprint arXiv:2502.11089},
  year={2025},
  url={https://arxiv.org/abs/2502.11089}
}
'''
bib.write_text(text)
print('GPU/AMX mechanism models integrated into canonical sources; existing kernel/results preserved.')
