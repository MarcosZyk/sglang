"""Derive the architecture characterization from existing records; no benchmarks.

All ratios are geometric means of per-case median process ratios, matching
summarize.py. Phase fractions normalize componentwise median summed worker
nanoseconds; they are neither critical-path fractions nor PMU measurements.
"""
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
report = root / 'reports/kda_system'
paper = root / 'paper/generated'
paper.mkdir(parents=True, exist_ok=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def gm(values):
    return math.exp(statistics.mean(math.log(x) for x in values))

summary = json.loads((report / 'summary.json').read_text())
profile = json.loads((report / 'phase_profile.json').read_text())
scaling = json.loads((report / 'scaling_summary.json').read_text())
assert summary['complete'] and profile['complete'] and scaling['complete']
groups = []
for threads in [16, 64]:
    rows = [x for x in summary['native'] if x['threads'] == threads]
    assert len(rows) == 7
    outgoing = [x['layout_speedup'] for x in rows]
    core = [x['canonical_core_vs_materialized'] for x in rows]
    groups.append({
        'threads': threads, 'native_cases': len(rows),
        'outgoing_materialized_over_direct_gm': gm(outgoing),
        'outgoing_materialized_over_direct_range': [min(outgoing), max(outgoing)],
        'core_materialized_over_canonical_gm': gm(core),
        'core_materialized_over_canonical_range': [min(core), max(core)],
        'definition': 'Geometric mean/range of seven per-case medians of three process ratios; both candidates use AMX and BF16 temporaries.',
        'cases': [{'name': x['case']['name'], 'outgoing_ratio': x['layout_speedup'],
                   'core_ratio': x['canonical_core_vs_materialized']} for x in rows],
    })
phases = []
for threads in [16, 64]:
    row = next(x for x in profile['rows'] if x['threads'] == threads and x['mode'] == 0)
    ns = row['summed_worker_ns']
    total = sum(ns.values())
    assert total > 0
    fractions = {k: v / total for k, v in ns.items()}
    phases.append({'threads': threads, 'mode': 0, 'fractions': fractions,
                   'preparation_fraction': fractions['weighted_operand'] + fractions['delta_pack'],
                   'summed_component_medians_worker_ns': total,
                   'diagnostic_wall_ms': row['median_wall_ms'],
                   'definition': 'Fractions of the sum of componentwise median worker-time totals over seven instrumented windows; C64, one trained 1024-token image. Common allocation/release excluded.'})

footprint = []
for chunk in [16, 32, 64]:
    footprint.append({
        'chunk': chunk, 'fp32_state_bytes_per_head': 4 * 128 * 128,
        'bf16_A_plus_B_bytes': 2 * (128 * chunk + chunk * 128),
        'fp32_weighted_matrix_bytes_if_materialized': 4 * chunk * 128,
        'fp32_state_transpose_bytes_if_materialized': 4 * 128 * 128,
        'palette1_total_tile_bytes': 8 * 1024,
        'definition': 'Logical representation sizes, not allocation, traffic, tile schedule or measured cache residency. The common scratch allocation is larger.',
    })
result = {
    'complete': True, 'new_timing_measurements': False,
    'input_hashes': {str(p.relative_to(root)): digest(p) for p in
                     [report / 'summary.json', report / 'phase_profile.json', report / 'scaling_summary.json']},
    'same_amx_native': groups, 'direct_phase_accounting': phases,
    'logical_footprints': footprint,
    'resource_sweep': [{'threads': x['threads'], 'outgoing_ms': x['update_ms'],
                        'outgoing_materialized_over_direct': x['layout_speedup']} for x in scaling['rows']],
    'limits': [
        'No complete GPU-kernel timing reproduction; CPU controls test particular execution choices.',
        'No PMU/LFB, measured traffic, instruction overlap or critical-path utilization diagnosis.',
        'Intel permits host/AMX interleaving and parallel resource use; dependency order in the implemented kernel is the relevant constraint.',
        'InfAMAX full text unavailable; review of its design is limited to its verified abstract.',
        'Native image activations are from a trained first-attention subgraph; full-model quality and SLO remain unmeasured.',
    ],
}
(report / 'architecture_characterization.json').write_text(json.dumps(result, indent=2) + '\n')
macros = {
    'ArchPrepSixteen': f"{100 * phases[0]['preparation_fraction']:.1f}",
    'ArchPrepSixtyFour': f"{100 * phases[1]['preparation_fraction']:.1f}",
    'ArchLayoutSixteen': f"{groups[0]['outgoing_materialized_over_direct_gm']:.3f}",
    'ArchLayoutSixtyFour': f"{groups[1]['outgoing_materialized_over_direct_gm']:.3f}",
    'ArchCoreSixteen': f"{groups[0]['core_materialized_over_canonical_gm']:.3f}",
    'ArchCoreSixtyFour': f"{groups[1]['core_materialized_over_canonical_gm']:.3f}",
}
(paper / 'architecture_macros.tex').write_text(''.join('\\newcommand{\\' + k + '}{' + v + '}\n' for k, v in macros.items()))

sys.path.insert(0, str(root / '.cache/research_py'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig = plt.figure(figsize=(3.25, 3.8))
grid = fig.add_gridspec(4, 1, height_ratios=[1, .38, 1.1, .3], hspace=.40)
axes = [fig.add_subplot(grid[0]), fig.add_subplot(grid[2])]
legend_axes = [fig.add_subplot(grid[1]), fig.add_subplot(grid[3])]
for legend_ax in legend_axes:
    legend_ax.set_axis_off()
ax = axes[0]
keys = ['weighted_operand', 'delta_pack', 'state_decay', 'brgemm', 'state_layout']
labels = ['Weight + pack K', 'Gather + pack delta', 'State decay', 'Packed BRGEMM', 'Layout']
colors = ['#3573a1', '#78b5d6', '#9ca67c', '#d58c49', '#8b7a96']
left = np.zeros(2)
for key, label, color in zip(keys, labels, colors):
    values = np.array([100 * x['fractions'][key] for x in phases])
    ax.barh([1, 0], values, left=left, height=.46, label=label, color=color)
    left += values
ax.set_yticks([1, 0], ['16 workers', '64 workers'])
ax.set_xlim(0, 100)
ax.set_xticks([0, 50, 100])
ax.set_title('(a) Direct C64: worker-time shares (%)', loc='left')
handles, legend_labels = ax.get_legend_handles_labels()
legend_axes[0].legend(handles, legend_labels, loc='center', ncol=2,
                      frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=.8)
ax = axes[1]
pos = np.arange(2)
width = .32
outgoing = [x['outgoing_materialized_over_direct_gm'] for x in groups]
core = [x['core_materialized_over_canonical_gm'] for x in groups]
ax.bar(pos - width/2, outgoing, width, color='#3573a1', label='Outgoing: direct packing')
ax.bar(pos + width/2, core, width, color='#9ca67c', label='Core: canonical orientation')
ax.axhline(1, color='#555555', linewidth=.6)
ax.set_ylim(.8, 1.46)
ax.set_xticks(pos, ['16 workers', '64 workers'])
ax.set_ylabel('Same-AMX ratio (GM)')
ax.set_title('(b) Materialized time / candidate time', loc='left')
for xs, ys in [(pos-width/2, outgoing), (pos+width/2, core)]:
    for x, y in zip(xs, ys):
        ax.text(x, y+.025, f'{y:.3f}', ha='center', fontsize=7)
handles, legend_labels = ax.get_legend_handles_labels()
legend_axes[1].legend(handles, legend_labels, loc='center', frameon=False, fontsize=6.5, ncol=1)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
fig.subplots_adjust(left=.23, right=.985, top=.95, bottom=.025)
fig.savefig(paper / 'architecture_characterization.pdf', bbox_inches='tight', pad_inches=.04)
fig.savefig(report / 'architecture_characterization.png', dpi=180, bbox_inches='tight', pad_inches=.04)
plt.close(fig)
print(json.dumps({'complete': True, 'macros': macros, 'new_timing_measurements': False}, indent=2))
