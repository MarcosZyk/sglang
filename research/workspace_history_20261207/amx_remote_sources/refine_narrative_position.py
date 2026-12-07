"""Refine the architectural KDA narrative; leave experiments and runtime code untouched."""
from pathlib import Path
import hashlib,json,datetime
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace')
OUT=ROOT/'reports/kda_system/narrative_literature_20261106'
OUT.mkdir(parents=True,exist_ok=True)

def put(name,text):
    p=ROOT/name
    p.write_text(text.strip()+'\n')

put('paper/introduction.source.tex',r'''
\section{Introduction}
Language and vision--language models are becoming shared infrastructure for interactive assistants, document understanding and agents. Their workloads combine short interactions, large documents, image observations and long reasoning contexts, producing heterogeneous and bursty demand \cite{servegen,sglang_paper,distserve,mooncake}. Batching, cache management and scheduling improve the use of a GPU deployment \cite{vllm,sarathi}, but a fixed GPU fleet has finite capacity to absorb this demand. Expanding inference onto CPU servers provides an additional execution resource alongside GPUs.

Intel Advanced Matrix Extensions (AMX) make this opportunity practical by equipping CPU cores with BF16 matrix multiplication and FP32 accumulation \cite{intel_amx}. Chorus demonstrates CPU--GPU cooperative inference, while InfAMAX studies how to turn AMX's matrix capability into efficient LLM execution \cite{chorus,infamax}. The opportunity now extends to the attention operators in modern recurrent models. To exploit it, we need kernels designed for the way a CPU core prepares data and feeds its matrix unit.

We study Kimi Delta Attention (KDA), used in Kimi Linear and the Kimi K3 vision--language decoder \cite{kimi_linear,kimi_k3}. KDA represents history with a fixed-size matrix state, combining channelwise forgetting with a feedback correction for each token. Its chunk formulation converts a sequential recurrence into matrix products, connecting expressive recurrent attention with efficient long-sequence execution \cite{fastweights,delta_parallel,gated_delta,kimi_linear}. The same operator processes text embeddings and projected image features. KDA is therefore a concrete target for extending modern language and multimodal inference onto AMX, with a shared kernel design across input modalities.

The research question is \emph{how to organize KDA's computation around AMX's execution architecture}. GPU KDA kernels use cooperative threads and on-chip fragments to produce gated operands and update state tiles \cite{gla,fla,flashkda}. An AMX CPU core instead constructs these operands with SIMD instructions, moves them through caches and consumes them through a separate tile-register interface. A fast matrix product alone does not make this path efficient: channel-gate scans, feedback transposition and operand packing can dominate its surrounding work. Moreover, splitting the state into finer tasks exposes more parallelism but repeats the same gated-key construction. GPU tile choices consequently do not determine the best AMX layout or task granularity.

We develop an architecture-specific KDA kernel design around \emph{operand production and state-task granularity}. Comparative GPU and AMX models identify the governing tradeoff: finer value-row tasks help when streams and heads underfill CPU cores, whereas larger tasks share preparation once enough parallelism is available. Three design elements follow. Layout-native operand production combines contiguous SIMD transpose-and-pack with an adjacent-row gate scan that directly emits AMX-compatible BF16 pairs. Dependency-aware state partitioning assigns disjoint value rows and focused workspace to CPU workers. Model-guided configuration jointly selects chunk and value-row dimensions. Together, these elements map KDA's channelwise recurrence onto the CPU's SIMD, cache and matrix resources.

We implement the kernel in a CPU extension and integrate its operand transformations into SGLang \cite{sglang_paper,sglang}. Evaluation crosses seven trained token geometries, four local head counts and five core budgets. Against a fully tuned conventional kernel, the selected state update achieves \OptLeanGM{}$\times$ geometric-mean speedup, including 1.450$\times$ at 96 heads and 32 cores. Factorial experiments isolate the design elements, while complete KDA calls and trained decoder layers measure their effect at larger execution boundaries. Our contribution is a practical architectural design for KDA on AMX, supported by a cost model and an implementation that exposes when matrix acceleration is limited by producing its operands. This provides a path for recurrent-attention inference to use CPU compute alongside existing GPU capacity.
''')

put('paper/abstract.source.tex',r'''
Intel Advanced Matrix Extensions (AMX) create an opportunity to expand inference capacity with CPU execution alongside GPUs. We study how to realize this opportunity for Kimi Delta Attention (KDA), the recurrent operator used in Kimi Linear and the Kimi K3 vision--language decoder. GPU KDA kernels organize gated operands and state tiles through cooperative threads and on-chip fragments. AMX instead consumes SIMD-produced operands through caches and a separate tile-register interface, making operand production and CPU task granularity central design decisions. We formulate comparative execution models and derive the tradeoff between exposing independent state tasks and repeating gated-key construction. This analysis guides three design elements: layout-native operand production through blocked transpose-and-pack and paired gate scanning; dependency-aware value-row partitioning with focused workspace; and joint chunk/row configuration selection. Across seven trained token geometries, four head counts and five core budgets, the selected state update achieves \OptLeanGM{}$\times$ geometric-mean speedup over a conventional kernel with identical reduced workspace and exhaustive tuning, reaching 1.450$\times$ at 96 heads and 32 cores. Factorial and integrated-call experiments evaluate the resulting mechanisms. Our work provides an architecture-specific KDA execution design for AMX and shows how recurrent-attention kernels should jointly organize vector producers, matrix operands and parallel tasks.
''')

p=ROOT/'paper/background_motivation.source.tex'
s=p.read_text()
s=s.replace('Their cost must enter the execution design alongside matrix throughput \\cite{roofline,chorus,infamax}.','Their cost must enter the execution design alongside matrix throughput \\cite{roofline,chorus,infamax}. Even within the GPU family, FlashAttention-4 redesigns attention when matrix throughput grows faster than the units that supply its operands \\cite{flashattention4}. Moving KDA to AMX changes both this resource balance and the operand interface, motivating a corresponding kernel redesign.')
s=s.replace('Thus one long stream and several shorter streams with the same total tokens require different configurations. This motivates a joint model of operand preparation, state access and task ownership.','Thus one long stream and several shorter streams with the same total tokens require different configurations. Our design models this current-call geometry through stream lengths $\\{L_i\\}$, independent states $B$, local heads $H$ and cores $P$. A one-token decode remains a short call even after a long history, because that history is already represented by the recurrent state. These variables connect the serving workload to operand preparation, state access and task ownership.')
p.write_text(s)

p=ROOT/'paper/mechanism_model.source.tex'
s=p.read_text().replace('\\section{Execution Models and AMX Design}','\\section{Architectural Design of KDA on AMX}')
s=s.replace('Our design follows from the cost of mapping \\cref{eq:update} onto each architecture. GPU tiles are governed by cooperative execution and residency; AMX tasks are governed by SIMD operand production and assignment to CPU cores. Both models include the work around the matrix product. We first derive the configuration tradeoff, then reduce its dominant terms.','Our design maps \\cref{eq:update} onto the CPU core\'s SIMD, caches and AMX tiles. We first compare the GPU and AMX cost structures. The resulting model guides three design elements: constructing operands directly in the matrix consumer\'s layout, partitioning independent state rows across cores, and selecting chunk and row dimensions together (\\cref{fig:kernel-design}).')
s=s.replace('$\\omega_g$ represents measured overlap.','$\\omega_g$ represents overlap enabled by the execution mapping.')
s=s.replace('\\cite{flashattention,flashattention2,flashattention3}.','\\cite{flashattention,flashattention2,flashattention3,flashattention4}.')
start=s.index('\\subsection{Construct operands in the consumer\'s layout}')
end=s.index('\\subsection{Select chunk and row dimensions jointly}',start)
s=s[:start]+r'''\subsection{Layout-native operand production}
The first design element reduces $u_\Delta$ and $u_W$ by connecting KDA's vector producers directly to the matrix consumer. For $\Delta^\top$, the conventional path gathers columns from different FP32 rows. We instead load a contiguous $16\times16$ block, transpose it in SIMD registers and emit BF16 directly in the matrix operand's layout. The incoming-state operand uses the same blocked transformation. Contiguous loads and register transposition replace scattered source accesses while preserving the canonical FP32 serving state.

The weighted-key producer requires a different transformation because its values are created by the reverse gate scan. We process adjacent odd/even token rows together, maintain their channel gates and weighted keys in registers, and emit the two BF16 rows directly in the paired B-operand layout. This preserves the gate multiplication order while removing odd-row FP32 staging. The transpose-and-pack path handles KDA's feedback and state tensors; the paired scan handles its channel-gated key producer. Both specialize CPU operand packing to KDA's computation \cite{goto_gemm,onednn,sme}.

\subsection{Dependency-aware state partitioning}
The second design element uses the independence of outgoing value rows to expose CPU parallelism. Once the causal solve produces $\Delta$, row tasks update disjoint slices of the FP32 state without reductions or inter-worker synchronization. Each task retains chunk order for its recurrent stream and owns its operand buffers. Its workspace contains only the outgoing product's buffers; full chunks overwrite them, and tails zero padded entries. This reduces worker setup $a_0$ and keeps state access and operand preparation local to the assigned task.

The partition is deliberately coupled to producer reuse. Every value-row task constructs the same $W$ for its stream/head, so splitting rows trades shorter tasks for repeated scans. Equation~\eqref{eq:cpu-crossover} provides the decision rule: split an underfilled assignment to obtain enough tasks, then use larger row tiles once cores are saturated. For example, a single stream with 12 heads exposes only 12 whole-head tasks to 96 cores; splitting each state into eight 16-row tasks exposes 96. A stream with 96 heads already supplies enough whole-head tasks to 32 cores, making preparation reuse more valuable than additional splitting.

''' +s[end:]
s=s.replace('\\subsection{Select chunk and row dimensions jointly}','\\subsection{Model-guided chunk and row selection}')
s=s.replace('This deployment keeps recurrent-state ownership explicit: each task writes disjoint value rows in its indexed FP32 slot, and stream boundaries preserve chunk order.','The indexed-state interface preserves the same ownership rule and stream order across calls.')
p.write_text(s)

p=ROOT/'paper/main.source.tex'
s=p.read_text()
s=s.replace('FlashAttention and its successors optimize softmax attention through tiling, work partitioning and asynchronous execution \\cite{flashattention,flashattention2,flashattention3};','FlashAttention and its successors optimize softmax attention through tiling, work partitioning and architecture-specific pipelines \\cite{flashattention,flashattention2,flashattention3,flashattention4};')
s=s.replace('These methods accelerate score/KV products, whereas our execution target is KDA\'s channel-gated scan and recurrent feedback products. We evaluate transferable packing and partitioning choices through controls that compute the same KDA equation. CPU recurrence and general AMX support in llama.cpp provide the software foundation \\cite{llama}.','These works demonstrate the value of CPU architectural design for their target operators. Our target is KDA: its channel-gated scans and feedback products require their own operand construction and state-task mapping on AMX. CPU KDA recurrence and a general AMX matrix backend are also available in llama.cpp \\cite{llama}. We develop a chunked AMX execution path for this recurrent operator and evaluate its design against tuned implementations of the same KDA update.')
s=s.replace('Factorial and integrated-call experiments','Factorial and integrated-call experiments')
s=s.replace('Blocked transpose-and-pack, paired gated-key production and focused workspace reduce that cost, while finite configuration selection balances it against task supply.','Layout-native operand production reduces that cost, dependency-aware partitioning exposes state parallelism, and joint configuration selection balances preparation reuse against task supply.')
p.write_text(s)

p=ROOT/'paper/references.bib'
s=p.read_text()
if '@article{flashattention4,' not in s:
 s+=r'''
@article{flashattention4,
 author={Zadouri, Ted and Hoehnerbach, Markus and Shah, Jay and Liu, Timmy and Thakkar, Vijay and Dao, Tri},
 title={{FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling}},
 journal={arXiv preprint arXiv:2603.05451}, year={2026},
 url={https://arxiv.org/abs/2603.05451}}
'''
p.write_text(s)

p=ROOT/'research/kda_system/build_mechanism_manuscript.py'
s=p.read_text().replace("terms=['References','Mechanism Models','GPU: cooperative','AMX CPU:','Representation and','Evaluation','Mechanism Model Assumptions']", "terms=['References','Background and Motivation','Architectural Design of KDA','GPU model:','AMX model:','Layout-native operand','Dependency-aware state','Model-guided chunk','Evaluation','Related Work','Conclusion','Assumptions, Derivation']")
p.write_text(s)

names=['paper/introduction.source.tex','paper/background_motivation.source.tex','paper/mechanism_model.source.tex','paper/main.source.tex','paper/abstract.source.tex','paper/references.bib']
(OUT/'narrative_revision.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'position':'Architecture-specific KDA kernel design on AMX','design_elements':['layout-native operand production','dependency-aware state partitioning','model-guided chunk and row selection'],'sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names},'runtime_or_experiment_changes':False},indent=2)+'\n')
print('Narrative and bibliography refined; runtime and experimental sources unchanged.',flush=True)
