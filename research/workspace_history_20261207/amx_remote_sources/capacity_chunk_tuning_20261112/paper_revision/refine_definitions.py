"""Clarify symbols in the reviewed capacity paragraph, preserving candidate1."""
from pathlib import Path
import hashlib,json,shutil
R=Path("/workspace");P=R/"paper";O=R/"reports/kda_system/capacity_chunk_tuning_20261112/paper_revision"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
receipt=json.loads((O/"SOURCE_RECEIPT.json").read_text())
E=P/"evaluation_results.source.tex";assert sha(E)==receipt["changed_source_sha256"]
assert not (O/"candidate_v1").exists()
shutil.copytree(O/"build",O/"candidate_v1")
shutil.copy2(E,O/"candidate_v1/evaluation_results.source.tex")
old=E.read_text()
needle="For request lengths $L_b$, its preparation grid contains $H\\sum_b\\lceil L_b/C\\rceil$ tasks, whereas its state grid contains $BH(D_v/B_v)$ tasks: each state task advances through the chunks of one request and head. Here $B_v$ is the number of state-value rows assigned to a task."
replacement="For a batch of $B$ requests with lengths $L_b$ and $H$ heads, let $N_c=\\sum_b\\lceil L_b/C\\rceil$ denote the number of chunks. The preparation grid contains $HN_c$ tasks, whereas the state grid contains $BH(D_v/B_v)$ tasks: each state task advances through the chunks of one request and head. Here $D_v=128$ is the value width of a head, and $B_v$ is the number of state-value rows assigned to a task."
assert old.count(needle)==1
new=old.replace(needle,replacement).replace("Matching preparation tasks to workers increases useful concurrency but also enlarges the full inverse.","Preparation concurrency trades against the work of constructing the full inverse.")
E.write_text(new);refined=dict(receipt,changed_source_sha256=sha(E),parent_receipt_sha256=sha(O/"SOURCE_RECEIPT.json"),
       refinement="Define B,H,L_b,N_c,D_v,B_v before using them. State the capacity/work tradeoff without implying a universal increase in concurrency.")
(O/"SOURCE_REFINED.json").write_text(json.dumps(refined,indent=2)+"\n")
print("CAPACITY SYMBOLS CLARIFIED",flush=True)
