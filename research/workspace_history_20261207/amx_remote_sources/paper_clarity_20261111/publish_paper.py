"""Verify the mathematical exposition and frozen evidence; publish the reviewed PDF."""
import os, sys, json, hashlib, shutil, re
from pathlib import Path
from datetime import datetime,timezone
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
sys.path.insert(0,"/workspace/.cache/research_py")
import numpy as np

ROOT=Path("/workspace");PAPER=ROOT/"paper"
R=ROOT/"reports/paper_clarity_20261111";BUILD=R/"build"
BROOT=ROOT/"reports/kda_system/gpu_naive_port_v5_20261111"
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

# Untimed FP64 checks of the equations in the manuscript, not benchmark timings.
rng=np.random.default_rng(20261111)
math_checks=[]
for m,dk,dv in [(1,8,4),(17,8,4),(32,128,128),(64,128,128)]:
    k=rng.normal(size=(m,dk));k/=np.linalg.norm(k,axis=1,keepdims=True)
    q=rng.normal(size=(m,dk));q/=np.sqrt(dk)
    v=rng.normal(size=(m,dv))
    alpha=rng.uniform(.65,1.,size=(m,dk))
    beta=rng.uniform(0.,1.,size=m)
    sin=rng.normal(size=(dv,dk))
    state=sin.copy();ot=[]
    for i in range(m):
        state=state*alpha[i][None,:]
        delta=beta[i]*(v[i]-state@k[i])
        state+=np.outer(delta,k[i])
        ot.append(state@q[i])
    ot=np.stack(ot)
    d=np.cumprod(alpha,axis=0)
    kb=k*d;qb=q*d
    A=np.eye(m);F=np.zeros((m,m))
    for i in range(m):
        for j in range(i+1):
            pij=np.prod(alpha[j+1:i+1],axis=0)
            F[i,j]=q[i]@(k[j]*pij)
            if j<i:A[i,j]=beta[i]*(k[i]@(k[j]*pij))
    rhs=beta[:,None]*(v-kb@sin.T)
    delta_cpu=np.empty_like(rhs)
    for i in range(m):
        delta_cpu[i]=rhs[i]-A[i,:i]@delta_cpu[:i]
    M=np.linalg.solve(A,np.eye(m))
    delta_gpu=M@(beta[:,None]*v)-(M@(beta[:,None]*kb))@sin.T
    W=np.stack([k[j]*np.prod(alpha[j+1:],axis=0) for j in range(m)])
    o=qb@sin.T+F@delta_cpu
    sout=sin*d[-1][None,:]+delta_cpu.T@W
    discrepancies={
        "chunk_readout_vs_tokens":float(np.max(np.abs(o-ot))),
        "chunk_state_vs_tokens":float(np.max(np.abs(sout-state))),
        "direct_solve_vs_inverse":float(np.max(np.abs(delta_cpu-delta_gpu)))}
    assert max(discrepancies.values())<1e-11,discrepancies
    # The explanatory unit-key/full-write identity.
    old=sin*alpha[0][None,:]
    fixed=old+np.outer(v[0]-old@k[0],k[0])
    assert np.max(np.abs(fixed@k[0]-v[0]))<1e-11
    math_checks.append({"m":m,"Dk":dk,"Dv":dv,**discrepancies})
owner_checks=[]
weights=[w for w in (6,10,21,46) for _ in range(32)]
for p in (64,96):
    loads=[0]*p
    for w in sorted(weights,reverse=True):
        ix=min(range(p),key=lambda j:(loads[j],j));loads[ix]+=w
    lower=max(max(weights),sum(weights)/p)
    assert max(loads)==lower==46
    owner_checks.append({"workers":p,"LPT_peak_chunks":max(loads),
                         "constant_chunk_lower_bound":lower})

# Check both worked examples as mathematical exposition, never timed results.
example_s=np.array([[2.,0.],[0.,3.]])
example_alpha=np.array([.5,1.])
example_key=np.array([1.,0.])
example_value=np.array([2.,1.])
example_decayed=example_s*example_alpha[None,:]
example_prediction=example_decayed@example_key
example_delta=example_value-example_prediction
example_updated=example_decayed+np.outer(example_delta,example_key)
assert np.array_equal(example_decayed,np.array([[1.,0.],[0.,3.]]))
assert np.array_equal(example_prediction,np.array([1.,0.]))
assert np.array_equal(example_delta,np.array([1.,1.]))
assert np.array_equal(example_updated,np.array([[2.,0.],[1.,3.]]))
assert np.array_equal(example_updated@example_key,example_value)
scalar_state=0.;scalar_writes=[]
for value in (2.,3.):
    correction=value-scalar_state
    scalar_writes.append(correction)
    scalar_state+=correction
assert scalar_writes==[2.,1.] and scalar_state==3.
worked_examples={"two_coordinate_update":True,"two_token_feedback":True}

# Exposition dependencies: explain the terms before presenting their mechanisms.
bg=(PAPER/"background_motivation.source.tex").read_text()
design=(PAPER/"mechanism_model.source.tex").read_text()
assert bg.index(r"\emph{outer product}")<bg.index(r"\label{eq:linear-memory}")
assert bg.index(r"actual correction vectors")<bg.index(r"\label{eq:two-token-feedback}")
assert design.index(r"\emph{Packing}")<design.index(r"\input{execution_algorithms.source}")
assert design.index(r"\emph{reverse scan}")<design.index(r"\input{execution_algorithms.source}")
assert design.index(r"zero")<design.index(r"\label{eq:gpu-transform}")
assert design.index(r"\sigma(P)")<design.index(r"\label{eq:cpu-model}")
assert r"\mathrm{BlockedPack}" not in (PAPER/"execution_algorithms.source.tex").read_text()
assert r"\mathrm{PairedReverseScan}" not in (PAPER/"execution_algorithms.source.tex").read_text()

# Verify the experiment's original source/report and every retained raw worker file.
audit=json.loads((BROOT/"FINAL_AUDIT.json").read_text())
frozen_checks={}
for rel,expected in audit["hashes"].items():
    actual=sha(ROOT/rel);assert actual==expected,(rel,actual,expected)
    frozen_checks[rel]=actual
analysis=json.loads((BROOT/"benchmark/analysis.json").read_text())
for name,expected in analysis["raw_file_sha256"].items():
    path=BROOT/"benchmark"/name
    actual=sha(path);assert actual==expected,(name,actual,expected)
    frozen_checks[str(path.relative_to(ROOT))]=actual
plan=json.loads((BROOT/"benchmark/plan.json").read_text())
for rel,expected in plan["hashes"].items():
    # Original sources and compiled modules: no large model-activation rehash needed.
    if rel.startswith("research/") or (rel.startswith(".cache/") and rel.endswith(".so")):
        actual=sha(ROOT/rel);assert actual==expected,(rel,actual,expected)
        frozen_checks[rel]=actual

candidate=json.loads((R/"CANDIDATE_BUILD.json").read_text())
assert candidate["compiled"] and not candidate["undefined_references_or_citations"]
assert not candidate["overfull_boxes"]
pdf=BUILD/"main.pdf";assert sha(pdf)==candidate["pdf_sha256"]
assert (PAPER/"main.tex").read_bytes()==(PAPER/"main.source.tex").read_bytes()
assert (PAPER/"abstract.source.tex").read_bytes()==(PAPER/"generated/abstract.tex").read_bytes()
assert (PAPER/"evaluation_results.source.tex").read_bytes()==(PAPER/"generated/evaluation_results.tex").read_bytes()
pages=list((R/"pages").glob("page-*.png"))
assert len(pages)==candidate["pages"]
text=(BUILD/"main.text.txt").read_text()
for i in range(1,7):assert f"Figure {i}." in text
for i in range(1,4):assert f"Algorithm {i}" in text
assert "\\bibitem" in (BUILD/"main.bbl").read_text()
for unchanged in ("evaluation_setup.source.tex","evaluation_results.source.tex",
                  "references.bib","background_architecture_figure.source.tex"):
    assert (PAPER/unchanged).read_bytes()==(R/"previous_paper"/unchanged).read_bytes(),unchanged
original=json.loads((R/"PREVIOUS_PAPER_RECEIPT.json").read_text())
assert sha(R/"previous_paper/main.pdf")==original["hashes"]["main.pdf"]

# Match the reviewed build with the project entry PDF through an atomic replacement.
shutil.copyfile(BUILD/"main.bbl",PAPER/"main.bbl")
temp=PAPER/".main.paper_clarity_20261111.pdf"
shutil.copyfile(pdf,temp)
os.replace(temp,PAPER/"main.pdf")
assert sha(PAPER/"main.pdf")==candidate["pdf_sha256"]
source_files=[
    "main.source.tex","main.tex","abstract.source.tex","introduction.source.tex",
    "background_motivation.source.tex","mechanism_model.source.tex",
    "kda_recurrence_algorithm.source.tex","execution_algorithms.source.tex",
    "decode_algorithm.source.tex","background_architecture_figure.source.tex","implementation.source.tex",
    "evaluation_setup.source.tex","evaluation_results.source.tex",
    "related_work.source.tex","compact_appendix.source.tex","references.bib"]
receipt={
    "complete":True,"utc":datetime.now(timezone.utc).isoformat(),
    "published_pdf":"paper/main.pdf",
    "local_pdf":"/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/paper/main.pdf",
    "pages":candidate["pages"],"bytes":(PAPER/"main.pdf").stat().st_size,
    "sha256":sha(PAPER/"main.pdf"),
    "main_source_and_generated_routes_synchronized":True,
    "reviewed_pages":list(range(1,candidate["pages"]+1)),
    "visual_review":"All-page contact sheets and full-resolution algorithm/figure/model pages inspected; labels, arrows, legibility and pagination checked.",
    "undefined_references_or_citations":0,"overfull_boxes":0,
    "figures":6,"algorithms":3,
    "mathematical_checks":{"scope":"Untimed FP64 exposition checks; not performance measurements",
                            "identities":math_checks,"owner_bounds":owner_checks,"worked_examples":worked_examples},
    "frozen_source_report_and_raw_hashes_verified":frozen_checks,
    "previous_paper_archive":"reports/paper_clarity_20261111/previous_paper",
    "clarity_changes":"Progressive attention-to-memory derivation; two numerical examples; table roles before algebra; explained packing/scan operations; simplified primary models.",
    "source_sha256":{str((PAPER/name).relative_to(ROOT)):sha(PAPER/name)
                     for name in source_files}}
(R/"MAIN_PDF_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
candidate.update({"published":True,"published_path":"paper/main.pdf"})
(R/"CANDIDATE_BUILD.json").write_text(json.dumps(candidate,indent=2)+"\n")
print(json.dumps({"published":True,"local_pdf":receipt["local_pdf"],
    "pages":receipt["pages"],"bytes":receipt["bytes"],"sha256":receipt["sha256"],
    "frozen_hash_checks":len(frozen_checks),"mathematical_identity_checks":len(math_checks),
    "undefined_references_or_citations":0,"overfull_boxes":0},indent=2))
