"""Summarize selected-layer and CPU-pool evidence for one sweep."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for load in sorted(root.glob('load_*')):
    pool = [json.loads(s) for s in (load / 'pool_trace.jsonl').read_text().splitlines() if s]
    layer = [json.loads(s) for s in (load / 'layer_trace.jsonl').read_text().splitlines() if s]
    ix = {(x['control']['phase'], x['control']['rep'], x['control']['length'], x['control']['slot']): x for x in layer}
    for p in pool:
        c = p['control']
        if c['phase'] != 'measurement':
            continue
        l = ix[(c['phase'], c['rep'], c['length'], c['slot'])]
        before, after = p['pool_before'], p['pool_after']
        keys = set(before['requests_by_size']) | set(after['requests_by_size'])
        requested = {int(k): after['requests_by_size'].get(k, 0) - before['requests_by_size'].get(k, 0) for k in keys}
        keys = set(before['misses_by_size']) | set(after['misses_by_size'])
        missed = {int(k): after['misses_by_size'].get(k, 0) - before['misses_by_size'].get(k, 0) for k in keys}
        rows.append(dict(load=int(c['load']), length=int(c['length']), slot=c['slot'], rep=int(c['rep']),
                         layer_ms=l['layer_ns']['total']/1e6, layer_faults=l['scale_audit']['layer_minflt'],
                         proj_ms=l['attention_ns']['input_projection']/1e6,
                         proj_faults=l['scale_audit']['input_projection_minflt'],
                         op_ms=l['attention_ns']['operator_wall']/1e6,
                         op_faults=l['scale_audit']['kda_operator_minflt'],
                         forward_ms=p['forward_ms'], forward_faults=p['forward_minflt'],
                         reserve_ms=p['plan_reservation_ms'], reserve_bytes=p['plan_reservation_bytes'],
                         rss_kib=p['rss_after_kib'], cached_bytes=after['cached_bytes'],
                         live_bytes=after['live_bytes'], requests=requested, misses=missed,
                         peak_live={int(k):v for k,v in after['peak_live_by_capacity'].items()}))
for length in sorted({x['length'] for x in rows}):
    selected = [x for x in rows if x['length'] == length]
    print('LENGTH', length, 'rows', len(selected))
    for key in ('layer_ms','layer_faults','proj_ms','proj_faults','op_ms','op_faults','forward_ms','forward_faults','reserve_ms','reserve_bytes','rss_kib','cached_bytes','live_bytes'):
        print(' ', key, st.median(x[key] for x in selected))
    counts, misses = defaultdict(int), defaultdict(int)
    peak = defaultdict(int)
    for x in selected:
        for size, n in x['requests'].items(): counts[size] += n
        for size, n in x['misses'].items(): misses[size] += n
        for size, n in x['peak_live'].items(): peak[size] = max(peak[size], n)
    for size in sorted(counts, key=lambda s: counts[s]*s, reverse=True)[:35]:
        print('  SIZE', size, f'{size/1048576:.2f}MiB', 'requests', counts[size], 'misses', misses[size], 'peak_live', peak[size])
