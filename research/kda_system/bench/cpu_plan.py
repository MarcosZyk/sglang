"""CPU allocation from physical 40-core groups despite the flattened OS NUMA view."""
import argparse,json
from itertools import zip_longest
PREFERRED=(2,1,0)
def compact(cpus):
    values=sorted(set(cpus));ranges=[]
    for c in values:
        if ranges and c==ranges[-1][1]+1:ranges[-1][1]=c
        else:ranges.append([c,c])
    return ",".join(str(a) if a==b else f"{a}-{b}" for a,b in ranges)
def plan(cores,order="clustered"):
    assert cores in (32,48,64,80) and order in ("clustered","interleaved")
    sizes={2:cores if cores<=32 else cores//2 if cores<=64 else 32,
           1:0 if cores<=32 else cores//2 if cores<=64 else 32,
           0:max(0,cores-64)}
    groups={g:list(range(g*40+(16 if g==0 else 8),g*40+(16 if g==0 else 8)+sizes[g]))
        for g in PREFERRED}
    assert all(len(v)<=32 for v in groups.values())
    if order=="clustered":workers=sum((groups[g] for g in PREFERRED),[])
    else:
        # Balance extra static jobs across the two quiet physical groups first.
        workers=[c for row in zip_longest(groups[2],groups[1]) for c in row if c is not None]+groups[0]
    support_group=1 if cores<=32 else 0
    support=list(range(support_group*40+36,support_group*40+40))
    reserve=set(workers+support);reserve|={c+120 for c in tuple(reserve)}
    least=min(sizes.values())
    background_physical={c for c in range(120) if sizes[c//40]==least}-set(workers+support)
    housekeeping=background_physical|{c+120 for c in background_physical}
    assert len(workers)==cores==len(set(workers)) and set(workers).isdisjoint(support)
    return {"cores":cores,"worker_order":order,"worker_cpus":workers,"physical_group_counts":[sizes[g] for g in (0,1,2)],
        "support_cpus":support,"client_cpu":support[-1],"sampler_cpu":support[-2],
        "reserve":compact(reserve),"housekeeping":compact(housekeeping),
        "physical_groups":[[0,39],[40,79],[80,119]],"os_numa_nodes":1,
        "topology_basis":"Physical groups provided by user; OS exposes one NUMA node",
        "smt_sibling_offset":120,"maximum_compute_per_group":32}
def static_group_jobs(jobs,workers):
    counts=[0,0,0];n=len(workers);base,extra=divmod(jobs,n)
    for tid,cpu in enumerate(workers):counts[cpu//40]+=base+(tid<extra)
    return counts
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cores",required=True,type=int)
    p.add_argument("--order",default="clustered");p.add_argument("--field");a=p.parse_args()
    result=plan(a.cores,a.order)
    print(result[a.field] if a.field else json.dumps(result))
