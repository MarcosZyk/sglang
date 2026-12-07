"""Summarize head-TP trials without interpreting one host as multiple nodes."""
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys
assert Path('/.dockerenv').exists()
root = Path('/workspace')
r = root / 'reports/kda_system/tp'
plan = json.loads((r/'plan.json').read_text())
manifest = json.loads((r/'manifest.json').read_text())
assert plan['complete'] and manifest['complete']
def gm(values):
    return math.exp(statistics.mean(math.log(v) for v in values))
def latency(row, key):
    return row['variants'][key]['median_max_rank_ms']
def brief(values):
    return {'median': statistics.median(values), 'range': [min(values), max(values)], 'process_ratios': values}
rows = []
files = {}
check_count = 0
observations = 0
max_errors = {}
for world, threads in plan['configs']:
    groups = {}
    for rep in range(3):
        for isa in ['default', 'avx512']:
            path = r/f'tp{world}_t{threads}_{isa}_r{rep}.json'
            x = json.loads(path.read_text())
            assert x['complete'] and x['worker_source_sha256'] == plan['worker_source_sha256']
            assert x['world_size'] == world and x['threads_per_rank'] == threads
            groups[rep, isa] = x
            files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            for case in x['rows']:
                for variant in case['variants'].values():
                    assert len(variant['rank_windows_ms']) == 7
                    for ranks in variant['rank_windows_ms']:
                        assert len(ranks) == world and all(math.isfinite(t) and t>0 for t in ranks)
                        observations += len(ranks)
                    check_count += 1
                all_cpus = []
                for rank_row in case['rank_checks']:
                    all_cpus.extend(rank_row['affinity'])
                    checks = list(rank_row['parity'].values()) + [{'wrapper_output': rank_row['wrapper']}]
                    if rank_row['continuation']:
                        checks.append(rank_row['continuation'])
                    for check in checks:
                        for name, value in check.items():
                            if isinstance(value, dict):
                                assert value['finite'] and math.isfinite(value['normalized_rms']) and value['normalized_rms'] < .02
                                max_errors[name] = max(max_errors.get(name, 0), value['normalized_rms'])
                            else:
                                assert value is True
                            check_count += 1
                assert len(all_cpus) == len(set(all_cpus)) == world*threads
                check_count += 1
    names = [x['case'] for x in groups[0, 'default']['rows']]
    for index, name in enumerate(names):
        reps = []
        for rep in range(3):
            a = groups[rep, 'default']['rows'][index]
            b = groups[rep, 'avx512']['rows'][index]
            assert a['case'] == b['case'] == name
            # Stage denominator includes SIMD, FP32 and all capped BF16
            # formulations/chunks. Materialized AMX remains a separate control.
            cpu = [(latency(a,k), k, 'default') for k in a['variants'] if k.startswith(('outgoing_fp32', 'outgoing_simd'))]
            cpu += [(latency(b,k), k, 'avx512') for k in b['variants'] if k.startswith('outgoing_')]
            minimum = min(cpu)
            same_candidates = [(latency(a, f'outgoing_materialized{c}'), c) for c in [16,32,64]]
            same_best = min(same_candidates)
            direct = latency(a, 'outgoing_direct64')
            projected = latency(a, 'projected_core_policy')
            projected_cpu = [(latency(a, 'projected_core_'+k), k, 'default') for k in ['simd','fp32']]
            projected_cpu += [(latency(b, 'projected_core_'+k), k, 'avx512') for k in ['policy','materialized','simd','fp32']]
            projected_best = min(projected_cpu)
            reps.append({'rep': rep, 'outgoing_ms': direct,
                'outgoing_vs_cpu': minimum[0]/direct, 'outgoing_cpu_ms': minimum[0],
                'outgoing_cpu_method': minimum[1], 'outgoing_cpu_isa': minimum[2],
                'outgoing_same_chunk64': latency(a,'outgoing_materialized64')/direct,
                'outgoing_best_materialized': same_best[0]/direct,
                'outgoing_best_materialized_chunk': same_best[1],
                'core_policy_ms': latency(a,'core_policy'),
                'core_vs_materialized': latency(a,'core_materialized')/latency(a,'core_policy'),
                'projected_core_policy_ms': projected,
                'projected_core_vs_materialized': latency(a,'projected_core_materialized')/projected,
                'projected_core_vs_cpu': projected_best[0]/projected,
                'projected_core_cpu_method': projected_best[1], 'projected_core_cpu_isa': projected_best[2],
                'allreduce_ms': latency(a,'allreduce_hidden_bf16')})
        row = {'world_size': world, 'threads_per_rank': threads, 'aggregate_workers': world*threads,
               'case': name, 'heads_per_rank': 96//world,
               'lengths': groups[0,'default']['rows'][index]['lengths'],
               'active_state_bytes_per_rank': groups[0,'default']['rows'][index]['active_state_bytes_per_rank'],
               'allreduce_payload_bytes': groups[0,'default']['rows'][index]['allreduce_payload_bytes'],
               'replicates': reps}
        for key in [k for k in reps[0] if k != 'rep' and isinstance(reps[0][k], (float,int))]:
            row[key] = brief([x[key] for x in reps])
        rows.append(row)
aggregates = []
for world, threads in plan['configs']:
    native = [x for x in rows if x['world_size']==world and x['threads_per_rank']==threads and not x['case'].startswith('replayed_')]
    aggregates.append({'world_size': world, 'threads_per_rank': threads, 'aggregate_workers': world*threads,
        'native_cases': len(native),
        **{key+'_gm': gm([x[key]['median'] for x in native]) for key in ['outgoing_vs_cpu','outgoing_same_chunk64',
                                                                       'outgoing_best_materialized','core_vs_materialized',
                                                                       'projected_core_vs_materialized','projected_core_vs_cpu']},
        'outgoing_all_process_ge130_cases': sum(x['outgoing_vs_cpu']['range'][0]>=1.3 for x in native)})
result = {'complete': True, 'rows': rows, 'aggregates': aggregates,
          'trial_group_count': len(files), 'rank_process_count': sum(world*6 for world,threads in plan['configs']),
          'rank_timing_observations': observations, 'audited_checks': check_count, 'max_normalized_rms': max_errors,
          'input_hashes': files,
          'scope': 'Single-host, loopback Gloo; geometric means of per-case median process ratios. Groups from separate processes per ISA; no paired cross-ISA statistical claim. No multi-node SLO or full attention-layer result.'}
(r/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
lines = ['# Head-TP validation and single-host characterization', '',
    'These are measured single-host head shards with real loopback Gloo collectives. The projected-core boundary contains KDA core, trained output RMSNorm/gate, row-sharded BF16 output projection and BF16 AllReduce. It excludes input projection/short convolution, vision, MLA, MLP/MoE and full serving. The synthetic decode cases replay predetermined image activations.', '',
    '| TP | Workers/rank | Total workers | Native outgoing / CPU GM | Outgoing / materialized C64 GM | Outgoing / best materialized chunk GM | Projected core / materialized GM |',
    '|---:|---:|---:|---:|---:|---:|---:|']
for x in aggregates:
    lines.append(f"| {x['world_size']} | {x['threads_per_rank']} | {x['aggregate_workers']} | {x['outgoing_vs_cpu_gm']:.3f}× | {x['outgoing_same_chunk64_gm']:.3f}× | {x['outgoing_best_materialized_gm']:.3f}× | {x['projected_core_vs_materialized_gm']:.3f}× |")
lines += ['', 'Ratios are control latency / candidate latency. Every result is retained, including regressions. The candidate outgoing stage is fixed C64; the integrated policy is fixed C32 or SIMD for <=16. Choosing a different candidate chunk per TP case would require an additional policy study.', '',
    '| TP / workers per rank | Case | Outgoing ms | Outgoing / CPU | Same AMX C64 | Best materialized | Projected core ms | Projected core / materialized | Isolated AllReduce ms |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for x in rows:
    lines.append(f"| {x['world_size']} / {x['threads_per_rank']} | {x['case']} | {x['outgoing_ms']['median']:.3f} | {x['outgoing_vs_cpu']['median']:.3f}× | {x['outgoing_same_chunk64']['median']:.3f}× | {x['outgoing_best_materialized']['median']:.3f}× | {x['projected_core_policy_ms']['median']:.3f} | {x['projected_core_vs_materialized']['median']:.3f}× | {x['allreduce_ms']['median']:.3f} |")
lines += ['', f"The audit covers {len(files)} trial groups, {result['rank_process_count']} rank processes, {observations} rank timing observations and {check_count} checks. Raw files preserve each rank duration for all seven windows and all three process repetitions per ISA. Max-rank duration is a diagnostic synchronized-call metric; it is not p95 request latency. Isolated collective times are not additive critical-path shares.", '',
    'Fixed-total64 trials hold the aggregate CPU budget constant; fixed16-per-rank trials increase allocated cores on the same memory controllers. Neither adds independent node bandwidth. The harness loads full traces and retains full rank-0 projection weights for untimed validation; logical state/weight sharding is not a minimum physical-memory claim. No replicated full-model weight residency, RDMA, UCC/UCX, scheduling, task quality or SLO is measured.']
(r/'RESULTS.md').write_text('\n'.join(lines)+'\n')

sys.path.insert(0,str(root/'.cache/research_py'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig, axes = plt.subplots(1,2,figsize=(6.7,2.3))
for ax, configs, label in [(axes[0],[(1,16),(2,16),(4,16)],'16 workers per rank'),
                           (axes[1],[(1,64),(2,32),(4,16),(8,8)],'64 workers total')]:
    selected = [next(x for x in aggregates if (x['world_size'],x['threads_per_rank'])==config) for config in configs]
    for key, name, marker in [('outgoing_same_chunk64_gm','Outgoing vs C64 materialized','o'),
                             ('outgoing_best_materialized_gm','Outgoing vs best materialized','s'),
                             ('projected_core_vs_materialized_gm','Projected core vs materialized','^')]:
        ax.plot(range(len(selected)), [x[key] for x in selected], marker=marker, markersize=4, label=name)
    ax.set_xticks(range(len(selected)),[str(x['world_size']) for x in selected])
    ax.set_xlabel('TP degree (single host)')
    ax.set_title(label)
    ax.axhline(1,color='#666666',linewidth=.6)
    ax.set_ylabel('Native ratio (geometric mean)')
    ax.spines[['top','right']].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=6.5,frameon=False)
fig.subplots_adjust(left=.09,right=.985,top=.87,bottom=.28,wspace=.35)
fig.savefig(root/'paper/generated/tp_characterization.pdf',bbox_inches='tight')
fig.savefig(r/'tp_characterization.png',dpi=180,bbox_inches='tight')
plt.close(fig)
tex = ['\\begin{tabular}{@{}rrrrrr@{}}\\toprule',
       'TP & W/rank & Out/CPU & Out/C64 & Out/best & Proj/Ctrl\\\\\\midrule']
for x in aggregates:
    tex.append(f"{x['world_size']} & {x['threads_per_rank']} & {x['outgoing_vs_cpu_gm']:.3f} & {x['outgoing_same_chunk64_gm']:.3f} & {x['outgoing_best_materialized_gm']:.3f} & {x['projected_core_vs_materialized_gm']:.3f}\\\\")
tex.append('\\bottomrule\\end{tabular}')
(root/'paper/generated/tp_table.tex').write_text('\n'.join(tex)+'\n')
print(json.dumps({'complete':True,'aggregates':aggregates,'checks':check_count,'rank_observations':observations,'max_errors':max_errors},indent=2))
