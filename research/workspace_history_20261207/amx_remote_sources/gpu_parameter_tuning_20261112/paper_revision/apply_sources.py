"""Apply the three-level reference and updated model to archived paper sources."""
from pathlib import Path
import hashlib,json,datetime,difflib
assert Path("/.dockerenv").exists()
R=Path("/workspace");P=R/"paper";S=R/"research/kda_system/gpu_parameter_tuning_20261112/paper_revision";O=R/"reports/kda_system/gpu_parameter_tuning_20261112/paper_revision";A=O/"previous_paper"
archive=json.loads((O/"PREVIOUS_PAPER_RECEIPT.json").read_text())["hashes"]
assert not (O/"SOURCE_REVISION.json").exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(name,text):
    assert sha(P/name)==archive[name],name
    (P/name).write_text(text)
def replace_once(text,old,new):
    assert text.count(old)==1,old[:160]
    return text.replace(old,new)
for source,target in [("abstract.tex","abstract.source.tex"),("implementation.tex","implementation.source.tex"),("evaluation_setup.tex","evaluation_setup.source.tex"),("evaluation_results.tex","evaluation_results.source.tex")]:
    put(target,(S/source).read_text())

text=(P/"introduction.source.tex").read_text()
start=text.index("Our GPU and CPU execution models make the governing tradeoff explicit.")
assert start>0
text=text[:start]+r"""Our GPU and CPU execution models make the governing tradeoff explicit. GPU execution benefits from independent chunk preparation; CPU execution benefits from reducing the work of each ordered memory stream. The models explain how local parameter tuning changes operation rates while preserving inverse construction and stored interfaces, how chunk size balances state preparation against within-chunk feedback, and why one long stream can limit additional-core scaling. We implement the design through SGLang's CPU state interface and compare it with both a default and a locally tuned CPU port of the pinned SGLang GPU KDA graph. Both ports use standard AMX matrix support on the same processor. A 151-configuration local search strengthens the GPU-flow reference without changing its computation. Against that tuned reference, one globally selected 32-token AMX configuration reaches \ParamPrefillMin{}--\ParamPrefillMax{}$\times$ speedup and a \ParamPrefillGM{}$\times$ geometric mean across five prescribed request geometries. The contribution is a practical architectural design for KDA on AMX: its learned memory remains mathematically unchanged, while its computation and data lifetime follow the hardware that executes it.
"""
put("introduction.source.tex",text)

text=(P/"mechanism_model.source.tex").read_text()
text=replace_once(text,"We now compare two ways to execute that computation.","We now compare two computation flows, with local parameter tuning strengthening the GPU-flow CPU reference.")
text=replace_once(text,"A second set advances memory through chunks in order, splitting a head's value coordinates into 32-row fragments. This stage saves each chunk's incoming memory and corrections. A third set computes outputs in parallel, using 64-row value fragments.",
"A second set advances memory through chunks in order, splitting a head's value coordinates into fragments; the source defaults to 32 rows. This stage saves each chunk's incoming memory and corrections. A third set computes outputs in parallel, with a source-default width of 64 rows. Our tuned CPU reference adjusts these widths while keeping the same stages and stored interfaces.")
text=replace_once(text,"Memory advancement uses $r_s=\\lceil D_v/32\\rceil$ value fragments per head; output uses $r_o=\\lceil D_v/64\\rceil$.",
"Let $v_s$ and $v_o$ be the value-fragment widths of state advancement and output, respectively. Their source defaults are 32 and 64; the CPU reference may tune them. Memory advancement uses $r_s=\\lceil D_v/v_s\\rceil$ fragments per head; output uses $r_o=\\lceil D_v/v_o\\rceil$.")
marker=r"\paragraph{CPU: the busiest worker ends the call.}"
addition=r"""\paragraph{Local tuning preserves the GPU graph's work.}
On AMX, chunk length and value widths change task counts, scratch footprints, and effective rates. They retain the full inverse and the interfaces between preparation, state, and readout. At fixed head dimensions, an approximate time per token for the port is
\begin{equation}
 t_{\rm port}(C)\simeq a/C+b+cC+dC^2 .
 \label{eq:port-chunk-model}
\end{equation}
Here $a$ covers repeated memory/interface work per chunk, $b$ token-linear products, $c$ token-pair work, and $d$ the cubic per-chunk work of the merged inverse. Local blocking changes these effective coefficients. Direct solving removes the inverse-work family and its transformed tables; the streaming chunk model below retains fixed, linear, and token-pair terms. These models guide the finite parameter search and distinguish changing a rate from changing which computation is required.

"""
text=replace_once(text,marker,addition+marker)
text=replace_once(text,"We compare common C64 execution and the globally selected C32 configuration. The cache/vector constraints in \\cref{sec:cache-details} determine the effective local rates; the chunk model then balances repeated state-interface work against token-pair work.",
"Each flow selects one fixed configuration from its permitted local parameters. The locally tuned GPU-flow port selects C64; the streaming redesign selects C32. The cache/vector constraints in \\cref{sec:cache-details} determine the effective local rates; each flow's chunk model balances its retained state-interface and feedback work.")
put("mechanism_model.source.tex",text)

text=(P/"compact_appendix.source.tex").read_text()
text=replace_once(text,"The measured geometry study's largest normalized-RMS difference is 0.352\\%.","The final three-way geometry study's largest normalized-RMS difference is \\ParamNumericalMax{}\\%.")
text=replace_once(text,"New primary timings, all control cells, phase interventions, and numerical checks accompany that extension's reports.","The new three-way primary timings and parameter-only search are retained in \\nolinkurl{reports/kda_system/gpu_parameter_tuning_20261112/}; source-copy controls, phase interventions, and cache checks accompany the AMX extension's reports.")
marker=r"\section{Worker Scaling and Cache Tuning}"
text=replace_once(text,marker,(S/"parameter_appendix.tex").read_text()+"\n"+marker)
text=replace_once(text,r"\input{generated/cache_scaling_table}",r"\input{generated/parameter_scaling_table}")
put("compact_appendix.source.tex",text)

text=(P/"main.tex").read_text()
text=replace_once(text,r"\input{generated/cache_results_macros}",r"\input{generated/cache_results_macros}"+"\n"+r"\input{generated/parameter_results_macros}")
text=replace_once(text,"Complete-core measurements on the same processor demonstrate substantial prefill gains over a CPU port of GPU dataflow,","Complete-core measurements on the same processor demonstrate substantial prefill gains over a locally tuned CPU port of GPU dataflow,")
put("main.tex",text);put("main.source.tex",text)
changed={}
patch=[]
for name,h in archive.items():
    p=P/name
    if not p.exists() or sha(p)==h:continue
    changed[name]={"old_sha256":h,"new_sha256":sha(p)}
    if p.suffix==".tex":patch.extend(difflib.unified_diff((A/name).read_text().splitlines(keepends=True),p.read_text().splitlines(keepends=True),fromfile="previous_paper/"+name,tofile="paper/"+name))
(O/"INITIAL_SOURCE_DIFF.patch").write_text("".join(patch))
(O/"SOURCE_REVISION.json").write_text(json.dumps({"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"changes":changed,"source_sha256":sha(Path(__file__)),"main_sources_synchronized":(P/"main.tex").read_bytes()==(P/"main.source.tex").read_bytes()},indent=2)+"\n")
print("SOURCE REVISION",len(changed),"files",flush=True)
