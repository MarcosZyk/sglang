"""Pure metadata planning for placement64; no binding, pool, model or kernel execution."""
from __future__ import annotations


def plan_mapping(actual_rows, allocated_cpus, jobs):
    if len(actual_rows) != 64 or len(allocated_cpus) != 64:
        raise ValueError("Exactly64 existing OMP workers and allocated CPUs are required")
    if [row[0] for row in actual_rows] != list(range(64)):
        raise ValueError("Actual rows must be ordered by logical OMP worker ID")
    if len({row[1] for row in actual_rows}) != 64:
        raise ValueError("Actual original64 Linux TIDs must be independent")
    if any(row[3] != 1 or row[4] != 64 for row in actual_rows):
        raise ValueError("Existing full64 team with singleton masks is required")
    actual = [row[2] for row in actual_rows]
    if len(set(actual)) != 64 or set(actual) != set(allocated_cpus):
        raise ValueError("Actual mapping and exact allocated CPU set differ")
    if actual != sorted(allocated_cpus):
        raise ValueError("This initial SG control requires the recorded ascending actual order")
    if not isinstance(jobs, int) or jobs < 0:
        raise ValueError("Nonnegative whole-head job count required")
    groups = [[cpu for cpu in sorted(actual) if 40*d <= cpu < 40*(d+1)] for d in range(3)]
    if sum(map(len, groups)) != 64 or max(map(len, groups))-min(map(len, groups)) > 1:
        raise ValueError("Allocated cores must be balanced in the user physical groups")
    desired = []
    for offset in range(max(map(len, groups))):
        for group in groups:
            if offset < len(group):
                desired.append(group[offset])
    worker_for_bin = [actual.index(cpu) for cpu in desired]
    bin_for_worker = [desired.index(cpu) for cpu in actual]
    if sorted(bin_for_worker) != list(range(64)):
        raise ValueError("Worker/bin mapping is not a bijection")
    step = (jobs+63)//64
    def assignments(inverse):
        records=[]
        for worker,bin_id in enumerate(inverse):
            begin=bin_id*step
            records.append(dict(worker=worker,tid=actual_rows[worker][1],cpu=actual[worker],
                                bin=bin_id,begin=min(jobs,begin),end=min(jobs,begin+step),
                                active=begin<jobs))
        return records
    identity=assignments(list(range(64)))
    permuted=assignments(bin_for_worker)
    def domain_counts(records):
        return [sum(r["active"] and 40*d<=r["cpu"]<40*(d+1) for r in records) for d in range(3)]
    return dict(global_team=64,actual_rows=[list(row[:5]) for row in actual_rows],
                exact_allocated_cpu_set=list(allocated_cpus),actual_cpu_order=actual,
                desired_cpu_order=desired,worker_for_bin=worker_for_bin,bin_for_worker=bin_for_worker,
                identity_worker_to_bin=list(range(64)),permuted_worker_to_bin=bin_for_worker,
                jobs=jobs,original_jobs_per_bin=step,
                identity_active_domains=domain_counts(identity),
                permuted_active_domains=domain_counts(permuted),
                identity_assignments=identity,permuted_assignments=permuted,
                no_cpu_rebinding=True,no_new_executor=True,no_team_resize=True)


def mapping_tensors(plan):
    """Caller invokes once after a live cold mapping; tensors remain immutable."""
    import torch
    return (torch.tensor(plan["identity_worker_to_bin"],dtype=torch.int64),
            torch.tensor(plan["permuted_worker_to_bin"],dtype=torch.int64))
