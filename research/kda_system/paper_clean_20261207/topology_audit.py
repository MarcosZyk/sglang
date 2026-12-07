"""Reconcile host topology with the container's compute CPU allocation."""
from pathlib import Path
import argparse,json
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("input");p.add_argument("--output",required=True);a=p.parse_args()
def expand(text):
 out=[]
 for token in text.split(","):
  if "-" in token:
   lo,hi=map(int,token.split("-"));out.extend(range(lo,hi+1))
  else:out.append(int(token))
 return out
meta={};cpus={}
for line in Path(a.input).read_text().splitlines():
 cols=line.split("\t")
 if cols[0]=="cpu":
  cpu=int(cols[1]);cpus[cpu]={"siblings":expand(cols[2]),"core_id":int(cols[3]),"socket":int(cols[4]),"die":int(cols[5])}
 else:meta[cols[0]]=cols[1]
online=set(expand(meta["system_online"]));allocated=set(cpus)
physical={(r["socket"],r["core_id"]) for r in cpus.values()}
siblings=sorted({s for r in cpus.values() for s in r["siblings"] if s not in allocated and s in online})
domains=[sorted(cpu for cpu in cpus if cpu//40==group) for group in range(3)]
assert len(allocated)==len(physical)==96 and all(len(d)==32 for d in domains)
budgets={}
for P in (32,48,64,80):
 ordered=[domains[i%3][i//3] for i in range(P)]
 prefix=ordered[:32]
 budgets[str(P)]={"cpus":ordered,"domain_counts":[sum(cpu in d for cpu in ordered) for d in domains],
  "prefix32_counts":[sum(cpu in d for cpu in prefix) for d in domains]}
 assert budgets[str(P)]["prefix32_counts"]==[11,11,10]
result={"complete":True,"host_online_logical_cpus":len(online),"host_smt_active":meta["smt_active"]=="1",
 "container_allocated_logical_cpus":len(allocated),"container_unique_physical_cores":len(physical),
 "online_smt_siblings_outside_container":siblings,"physical_socket_count":len({r["socket"] for r in cpus.values()}),
 "binding_group_count":len(domains),"reported_die_ids":sorted({r["die"] for r in cpus.values()}),
 "binding_group_basis":"Configured cpu/40 groups; kernel die_id alone does not prove separate physical dies.","physical_exclusivity_verified":False,"budgets":budgets,"cpu_topology":cpus,
 "finding":"Container online CPU listing is filtered. It does not imply the host SMT siblings are offline or reserved. These siblings share physical execution resources with the selected compute cores."}
Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
print("HOST_TOPOLOGY_AUDIT",len(online),len(physical),len(siblings),result["host_smt_active"],flush=True)
