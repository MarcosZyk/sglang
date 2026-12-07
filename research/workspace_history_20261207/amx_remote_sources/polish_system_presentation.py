"""One-time space/readability polish; retain technical detail in the appendix."""
from pathlib import Path
assert Path('/.dockerenv').exists()
root=Path('/workspace');p=root/'paper/main.source.tex';s=p.read_text()
a=s.index('A matrix-coefficient control uses');b=s.index('\\subsection{Construct the outgoing',a)
detail=s[a:b]
s=s[:a]+r'''The complete-core policy and all comparison chunks are declared in the evaluation. Chunking amortizes state products over a burst, while SIMD avoids tile padding on short appends. We report per-case best controls as comparison envelopes, not as the deployed policy.

'''+s[b:]
a=s.index('Direct outgoing operands require');b=s.index('\\section{Implementation}',a)
detail+=s[a:b]
s=s[:a]+r'''Direct operands require $4CD$ BF16 bytes plus channel scratch. The implementation removes a weighted FP32 matrix and transposed FP32 outgoing state, but retains common core scratch; we do not claim minimum allocated workspace or measured DRAM traffic. BF16 temporary operands introduce approximation despite FP32 accumulation/state. CPU normalization remains FP32, so equation preservation does not imply bitwise GPU equivalence. All controls share scoped FTZ/DAZ and restore worker MXCSR. Numerical and continuation tests are reported separately.

'''+s[b:]
a=s.index('\\section{Related Work and Position}');b=s.index('\\section{Limitations}',a)
related=s[a:b]
s=s[:a]+r'''\section{Related Work and Position}
Kimi Linear establishes channelwise KDA, its expressivity and chunk algorithms \cite{kimi_linear}; FLA and FlashKDA provide direct implementation prior \cite{fla,flashkda}. CPU KDA recurrence already exists \cite{llama,k3c}, and SGLang supports AMX attention/GDN \cite{sglang}. Thus CPU availability, chunk mathematics, canonical state and generic fusion are not novelty claims. The intervention here is the reverse channelwise producer that constructs AMX operands for indexed FP32 outgoing accumulation.

CACPU optimizes causal softmax prefill \cite{cacpu}. Its score/normalization equation does not compute KDA's gated delta recurrence, but its blocking and AMX/AVX cooperation can still inform an implementation. We do not claim that these generic methods fail to transfer. FlashAttention supplies hardware-aware tiling prior \cite{flashattention}; SMEPilot studies matrix-extension placement/layout reuse \cite{sme}. SparAMX and DAMP constrain sparse or precision-based inference claims \cite{sparamx,damp}; we introduce neither sparsity nor state quantization.

Chorus's architectural characterization and attention/expert/collective customization are direct methodology prior \cite{chorus}. Its length-skewed decode boundaries differ from the image-burst KDA producer studied here. InfAMAX's verified abstract describes tile pipelining, prefetching, NUMA affinity and shape partitioning \cite{infamax}. Our intervention changes operand materialization, not those policies. InfAMAX's full text remained unavailable after retries, leaving exact implementation overlap open. The bounded source/full-text review found no explicit AMX-specific KDA execution design; this is a recorded opportunity, not exhaustive absence. Detailed positioning appears in the appendix.

'''+s[b:]
pos=s.index('\\section{Historical Full Result Tables}')
s=s[:pos]+r'''\section{Supplemental Design and Detailed Positioning}
'''+detail+related.replace('\\section{Related Work and Position}','\\subsection{Detailed literature position}')+s[pos:]
p.write_text(s)
# Keep chart labels short and put phase explanations inside the bars.
p=root/'research/kda_system/system_evaluation.py';s=p.read_text()
s=s.replace("ax.set_ylabel('Outgoing-state latency (ms; log scale)')", "ax.set_ylabel('State-update latency (ms)')")
s=s.replace("ax.set_ylim(top=ax.get_ylim()[1] * 1.8)", "ax.set_ylim(.35, 8)\nax.set_yticks([.5,1,2,4,8], ['0.5','1','2','4','8'])")
s=s.replace("axes[0].set_ylabel('CPU-envelope latency / Direct64 latency')", "axes[0].set_ylabel('Speedup over CPU envelope')")
s=s.replace("axes[1].set_ylabel('Outgoing-state latency GM (ms)')", "axes[1].set_ylabel('State-update latency GM (ms)')")
s=s.replace("axes[0].set_ylabel('Layer-controls latency / policy latency')", "axes[0].set_ylabel('Speedup over Layer-controls')")
s=s.replace("fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.65)", "fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.4)")
s=s.replace("axes[1].set_xlabel('Mean share of sequential split-layer wall time (%)')", "axes[1].set_xlabel('Mean split-layer wall time (%)')")
s=s.replace("axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.88),fontsize=6.5,frameon=False,ncol=1)", "for j in [0,1]:\n    axes[1].text(3,j,'Input',va='center',fontsize=6.5)\n    axes[1].text(62,j,'Output / residual / MLP',ha='center',va='center',fontsize=6.5)")
s=s.replace("bottom=.19,hspace=.72", "bottom=.12,hspace=.72")
p.write_text(s)
print('PRESENTATION POLISHED; supplemental detail retained')
