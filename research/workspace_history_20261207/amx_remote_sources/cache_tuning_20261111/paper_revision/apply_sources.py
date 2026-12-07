"""Apply the cache-design manuscript revision after its full-source archive."""
from pathlib import Path
import hashlib,json,difflib,datetime
R=Path("/workspace");assert Path("/.dockerenv").exists()
P=R/"paper";S=R/"research/kda_system/cache_tuning_20261111/paper_revision";O=R/"reports/kda_system/cache_tuning_20261111/paper_revision"
receipt=json.loads((O/"PREVIOUS_PAPER_RECEIPT.json").read_text());assert receipt["complete"]
files=["main.tex","main.source.tex","abstract.source.tex","introduction.source.tex","mechanism_model.source.tex","execution_algorithms.source.tex","implementation.source.tex","evaluation_setup.source.tex","evaluation_results.source.tex","compact_appendix.source.tex","references.bib"]
old={}
for name in files:
 p=P/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt["hashes"][name],name
 old[name]=p.read_text()
assert json.loads((O.parent/"AGGREGATE.json").read_text())["complete"]
new=dict(old)
def replace(name,a,b):
 assert new[name].count(a)==1,(name,a)
 new[name]=new[name].replace(a,b,1)
new["abstract.source.tex"]=r"""A fixed GPU fleet has finite capacity to serve growing inference demand. Intel Advanced Matrix Extensions (AMX), which accelerate matrix products inside CPU cores, offer additional compute for modern attention models. We study Kimi Delta Attention (KDA). Instead of retaining every historical key and value, KDA stores their learned associations in a fixed-size matrix: each token forgets selected associations, corrects the value predicted by its key, and reads the updated matrix with its query. GPU kernels prepare chunk feedback transformations in parallel, advance this memory, and store intermediates for a separate output stage. AMX changes the balance between that parallelism and its preparation costs. Our design keeps one request/head memory with a worker, solves its actual corrections directly, shares converted memory between prediction and readout, and produces the operand layout consumed by AMX. Vector registers retain each correction row through feedback and each memory row through decode. GPU and CPU execution models guide chunk granularity, cache reuse, and stream assignment. Against our CPU port of SGLang's GPU KDA design, complete prefill achieves \CachePrefillMin{}--\CachePrefillMax{}$\times$ speedup and a \CachePrefillGM{}$\times$ geometric mean over five ServeGen-derived geometries at 64 cores. Fixing C64 on both sides still gives \CacheFixedGM{}$\times$. The study shows how learned-memory attention can exploit AMX's cache and vector resources alongside its matrix throughput.
"""
replace("introduction.source.tex",
 "Vector instructions combine KDA's decay and transpose operations with the physical arrangement required by AMX.",
 "Vector instructions combine KDA's decay and transpose operations with the physical arrangement required by AMX. The design assigns different lifetimes to different storage levels: persistent memory belongs to an owner and fits L2, chunk-local corrections reuse L1, and the current feedback row remains in vector registers.")
replace("introduction.source.tex",
 "The models also explain how chunk size balances repeated state preparation against within-chunk feedback, and why a long stream can limit additional-core scaling.",
 "The models also explain how chunk size balances repeated state preparation against within-chunk feedback, how cache set mapping and independent vector accumulators constrain local blocking, and why a long stream can limit additional-core scaling.")
replace("introduction.source.tex",
 r"With identical 64-token chunks, the complete prefill numerical core improves by $1.43$--$2.43\times$, with a $2.05\times$ geometric mean across five prescribed request geometries.",
 r"With identical 64-token chunks, the complete prefill numerical core achieves a \CacheFixedGM{}$\times$ geometric-mean speedup. A globally selected 32-token AMX configuration reaches \CachePrefillMin{}--\CachePrefillMax{}$\times$ and a \CachePrefillGM{}$\times$ geometric mean across the same five prescribed request geometries.")
replace("mechanism_model.source.tex",
 "The computation uses cache-backed portions of memory.",
 "L1 holds frequently reused lines closest to the core, while the larger private L2 accommodates matrices and workspace beyond L1 capacity \\cite{hennessy_patterson}. The computation uses cache-backed portions of memory.")
replace("mechanism_model.source.tex",
 "Our vector producers combine the KDA-specific transformation with this necessary layout change.",
 "Our vector producers combine the KDA-specific transformation with this necessary layout change.\n\nThe incoming product in \\cref{eq:paired-incoming} needs the stacked weighted key/query rows in BF16. We compute their decay products in vector registers and emit BF16 rows directly, retaining the FP32 normalized vectors needed by coefficient construction. This avoids writing and rereading a separate FP32 $2C\\times D_k$ weighted-input table. At C64/D128 it removes 64 KiB of temporary storage and 128 KiB of logical local write/read traffic. The converted rows still pass through memory before AMX consumes them.")
replace("mechanism_model.source.tex",
 r"Our producer computes adjacent weighted-key rows together in vector registers and emits these BF16 pairs immediately (\cref{fig:kda-producers}b). This removes an FP32 weighted-key temporary and subsequent repacking.",
 r"The CPU reference's fused decay/conversion produces row-major BF16 end keys, while AMX consumes adjacent-token pairs. Our producer computes neighboring weighted-key rows together in vector registers and emits those BF16 pairs immediately (\cref{fig:kda-producers}b), avoiding the dense BF16 table's subsequent layout pass.")
replace("mechanism_model.source.tex",
 "\n\\subsection{Balance streams by their chunk count}",
 "\n"+(S/"cache_design.tex").read_text()+"\n\\subsection{Balance streams by their chunk count}")
replace("mechanism_model.source.tex",
 r"For $P$ workers, let $\sigma(P)$ cover entry, worker setup, dispatch, and joining. The estimated CPU time is",
 r"For $P$ workers, let $\sigma(P)$ cover worker setup, dispatch, and joining. The call also prepares an output of $T H D_v$ elements, where $T=\sum_b L_b$ is the total appended token count. Let $\zeta(P,T H D_v)$ account for this length-dependent output storage and page preparation. The estimated CPU time is")
replace("mechanism_model.source.tex",
 r"\widehat T_A=\sigma(P)+\tau_C\max_{1\le p\le P}\mathrm{load}_p",
 r"\widehat T_A=\sigma(P)+\zeta(P,T H D_v)+\tau_C\max_{1\le p\le P}\mathrm{load}_p")
replace("mechanism_model.source.tex",
 "We compare common C64 execution and a separately measured C32 configuration. The model links these chunk choices and the restricted owner schedule's scaling to explicit resource costs.",
 "We compare common C64 execution and the globally selected C32 configuration. The cache/vector constraints in \\cref{sec:cache-details} determine the effective local rates; the chunk model then balances repeated state-interface work against token-pair work. Together they guide local blocking and the restricted owner schedule's scaling.")
replace("execution_algorithms.source.tex",
 r"\STATE $\Delta_{i,:}\gets R_{i,:}-\sum_{j<i}A_{ij}\Delta_{j,:}$",
 r"\STATE $\Delta_{i,:}\gets R_{i,:}-\sum_{j<i}A_{ij}\Delta_{j,:}$"+"\n"+r"\STATE Keep the current row in registers; store once")
replace("implementation.source.tex",
 "The candidate changes the KDA-specific solve, operand producers, ownership, and intermediate lifetime.",
 "The candidate changes the KDA-specific solve, operand producers, ownership, and intermediate lifetime. An isolated extension contains the selected cache/vector tuning; its source-copy C64/C32 controls retain the original algorithm and precision. An explicit new-process installer binds the selected C32 implementation at the same SGLang interface.")
new["evaluation_setup.source.tex"]=(S/"evaluation_setup.tex").read_text()
new["evaluation_results.source.tex"]=(S/"evaluation_results.tex").read_text()
replace("compact_appendix.source.tex",
 r"\widehat T_A=\sigma(P)+",
 r"\widehat T_A=\sigma(P)+\zeta(P,T H D_v)+")
replace("compact_appendix.source.tex",
 r"The reference source and stage mapping are retained in \nolinkurl{research/kda_system/gpu_naive_port_v5_20261111/}; the candidate is \nolinkurl{research/kda_system/kda_flow.cpp}. Primary results, raw timings, all control cells, and the 103-check final audit are in \nolinkurl{reports/kda_system/gpu_naive_port_v5_20261111/}. Experiment sources and measurements remain frozen independently of the manuscript.",
 r"The CPU reference source and stage mapping are retained in \nolinkurl{research/kda_system/gpu_naive_port_v5_20261111/}; the selected AMX extension is in \nolinkurl{research/kda_system/cache_tuning_20261111/}. New primary timings, all control cells, phase interventions, and numerical checks accompany that extension's reports. The earlier 103-check reference/frontend audit remains frozen with the CPU-port artifact. Experiment sources and measurements are preserved independently of manuscript revisions.")
marker=r"\section{Worker Scaling and Evidence Scope}"
assert new["compact_appendix.source.tex"].count(marker)==1
new["compact_appendix.source.tex"]=new["compact_appendix.source.tex"].split(marker)[0]+(S/"cache_appendix.tex").read_text()
bib=r"""
@book{hennessy_patterson,
  author = {Hennessy, John L. and Patterson, David A.},
  title = {Computer Architecture: A Quantitative Approach},
  edition = {6},
  publisher = {Morgan Kaufmann},
  year = {2017}
}
"""
assert "hennessy_patterson" not in old["references.bib"];new["references.bib"]=old["references.bib"].rstrip()+"\n"+bib
for name in ["main.tex","main.source.tex"]:
 replace(name,r"\begin{document}",r"\input{generated/cache_results_macros}"+"\n"+r"\begin{document}")
 replace(name,
 "Decode retains each memory row through its vector update.",
 "SIMD registers retain each correction row during feedback, while cache/vector constraints guide local blocking. Decode retains each memory row through its vector update.")
assert new["main.tex"]==new["main.source.tex"]
diffs=[]
for name,text in new.items():
 if text==old[name]:continue
 diffs.append("".join(difflib.unified_diff(old[name].splitlines(keepends=True),text.splitlines(keepends=True),fromfile="previous/"+name,tofile="revised/"+name)))
 (P/name).write_text(text)
(O/"SOURCE_DIFF.patch").write_text("\n".join(diffs))
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),previous_receipt_sha256=hashlib.sha256((O/"PREVIOUS_PAPER_RECEIPT.json").read_bytes()).hexdigest(),
 aggregate_sha256=hashlib.sha256((O.parent/"AGGREGATE.json").read_bytes()).hexdigest(),main_sources_synchronized=True,
 source_hashes={name:hashlib.sha256((P/name).read_bytes()).hexdigest() for name in files})
(O/"SOURCE_REVISION.json").write_text(json.dumps(record,indent=2)+"\n");print("PAPER CACHE REVISION APPLIED",len(diffs),"files",flush=True)
