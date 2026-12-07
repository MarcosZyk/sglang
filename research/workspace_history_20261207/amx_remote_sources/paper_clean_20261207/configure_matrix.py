"""Generate the complete pre-registered direct contrast matrix after adjudication."""
from pathlib import Path
import argparse,json
p=argparse.ArgumentParser();p.add_argument("--final",choices=("S3","Shared"),required=True);a=p.parse_args()
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
def write(path,jobs,P=64):
 path.write_text(json.dumps({"cores":P,"pairs":5,"samples_per_arm":5,"wait_policy":"ACTIVE",
 "capture":False,"fixed_prefill":a.final,"jobs":jobs},indent=2)+"\n")
lengths=(1024,2048,4096,8192,16384,32768)
edges=[("G","S2"),("S2",a.final),("G",a.final),("G","S64"),("S64","S1"),("S1","S2")]
if a.final=="Shared":edges.append(("S3","Shared"))
write(HERE/"prefill_matrix.json",[{"id":f"prefill{L}_{x}_{y}","kind":"prefill","length":L,"contrast":[x,y]}
 for L in lengths for x,y in edges])
write(HERE/"natural_check.json",[{"id":f"natural8192_G_{a.final}","kind":"prefill","length":8192,
 "natural":True,"contrast":["G",a.final]}])
for P in (32,48,64,80):
 final=("Uniform1" if P==32 else "Shared") if a.final=="Shared" else ("Uniform1" if P==32 else "S3")
 jobs=[{"id":f"prefill16384_G_{final}","kind":"prefill","length":16384,"contrast":["G",final]},
 {"id":"prefill16384_G_S3_static","kind":"prefill","length":16384,"contrast":["G","S3"]}]
 if final=="S3":jobs=jobs[:1]
 for B in (1,4):jobs.append({"id":f"decodeB{B}_Base_FuseRow1","kind":"decode","batch":B,"contrast":["Base","FuseRow1"]})
 write(HERE/f"scaling{P}.json",jobs,P)
print("CLEAN_MATRIX_CONFIGURED",a.final)
