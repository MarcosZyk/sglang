"""Archive the published paper and integrate the capacity model/confirmation."""
from pathlib import Path
import hashlib,json,shutil,difflib,datetime
R=Path("/workspace");P=R/"paper";O=R/"reports/kda_system/capacity_chunk_tuning_20261112/paper_revision"
O.mkdir(parents=True,exist_ok=True);A=O/"previous_paper";assert not A.exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/"main.pdf")=="4f87deb40576ba1333478e0f37cb0f623ab257953e8758df9510332764572275"
files=[f for f in P.iterdir() if f.is_file() and f.suffix in [".tex",".bib",".bbl",".pdf"]]
files += [f for f in (P/"generated").iterdir() if f.is_file() and f.suffix in [".tex",".pdf",".svg",".png"]]
archive={}
for f in files:
    rel=f.relative_to(P);dest=A/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest);archive[str(rel)]=sha(dest)
E=P/"evaluation_results.source.tex";old=E.read_text()
new=old.replace("The strongest eligible tuning configuration keeps C64","The fixed policy selected on the two longer training singletons keeps C64")
assert new!=old
new=new.replace("One fixed parameter policy per implementation is used throughout final confirmation.","One fixed parameter policy per implementation is used throughout the primary five-geometry confirmation.")
section=r"""
\subsection{Task capacity and inverse work jointly determine chunks}
\label{sec:capacity-selection}
The GPU-flow port offers two distinct forms of concurrency. For request lengths $L_b$, its preparation grid contains $H\sum_b\lceil L_b/C\rceil$ tasks, whereas its state grid contains $BH(D_v/B_v)$ tasks: each state task advances through the chunks of one request and head. Here $B_v$ is the number of state-value rows assigned to a task. Thus changing chunk length alters preparation concurrency and work per task; changing $B_v$ alters state concurrency. In our AMX design, chunk length controls work within the independent request/head streams.

We test workload-derived parameters that target one, two, and four preparation tasks per CPU worker, along with candidates near the estimated 2 MiB L2 working-set boundary. This additional study confirms 17 contrasts across nine geometry/core cells, each using three accepted fresh processes and the same 5\% A/A criterion. Initial seven-window measurements and complete-cohort repeats with 11 or 21 windows retain identical numerical implementations and timing boundaries.

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{generated/kda_capacity_confirmation_v2.pdf}
\caption{Workload-derived CPU capacity tuning. Each bar is complete KDA latency divided by its same-process C64/V64 reference; error bars span three accepted processes. $C$ is token chunk length and $V$ is the state-value tile width. (a) H32 with 64 workers: labels above bars show preparation tasks. (b) H8, a subset of the captured H32 features, separates chunk and state concurrency. The AMX bar uses the direct reference/redesign ratio from the state-only cohort.}
\label{fig:capacity-confirmation}
\end{figure*}

Matching preparation tasks to workers increases useful concurrency but also enlarges the full inverse. Its block merge performs $O(N_cHC^3)$ work; two FP32 scratch matrices require $8C(C+16)$ bytes per executing worker with the selected stride padding. At 1,286 tokens, H32, and 64 workers, C656 creates exactly 64 preparation tasks, yet complete latency rises from 4.844 to 12.624 ms (\cref{fig:capacity-confirmation}a). Independent observer timings show combined coefficient/inverse/recompute time rising from 2.50 to 13.95 ms, while state time falls from 0.945 to 0.640 ms. The inverse's FP32 block-dot count grows by 73.2$\times$ and its scratch grows from 40 KiB to 3.36 MiB per worker. CPU chunk selection therefore needs both task capacity and preparation cost.

Actual task assignment adds an integer constraint: the installed OpenMP backend gives each worker $\lceil J/P\rceil$ consecutive jobs for a phase with $J$ jobs and $P$ workers. Only $\lceil J/\lceil J/P\rceil\rceil$ workers receive jobs; 96 jobs use 48 workers at $P=80$, and 96 at $P=96$. For H8, retaining C64 and shrinking the state tile from 64 to 16 increases state tasks from 16 to 64 and reduces complete latency from 2.558 to 2.240 ms, a 1.14$\times$ gain. The AMX redesign reaches a further 1.14$\times$ over this stronger H8 reference. This separates filling the state grid from increasing each inverse.

"""
needle="\\subsection{Worker scaling exposes the longest owner}"
assert new.count(needle)==1;new=new.replace(needle,section+needle)
E.write_text(new)
F=R/"reports/kda_system/capacity_chunk_tuning_20261112/figures/kda_capacity_confirmation_v2.pdf"
dest=P/"generated/kda_capacity_confirmation_v2.pdf";assert not dest.exists();shutil.copy2(F,dest)
(O/"SOURCE_DIFF.patch").write_text("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="previous/evaluation_results.source.tex",tofile="paper/evaluation_results.source.tex")))
receipt={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"old_pdf_sha256":archive["main.pdf"],"archive_hashes":archive,
         "changed_source":"paper/evaluation_results.source.tex","changed_source_sha256":sha(E),"figure_sha256":sha(dest),
         "aggregate_sha256":sha(R/"reports/kda_system/capacity_chunk_tuning_20261112/AGGREGATE_round03.json"),
         "model_audit_sha256":sha(R/"reports/kda_system/capacity_chunk_tuning_20261112/CAPACITY_MODEL_AUDIT.json"),
         "scope":"Add capacity-derived CPU parameter evidence and model. Original frozen main comparison and generated evidence remain intact; fixed-policy selection is described explicitly."}
(O/"SOURCE_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CAPACITY PAPER SOURCES PREPARED",flush=True)
