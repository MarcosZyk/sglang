"""Summarize two-load A3B pool validation against the default allocator audit."""
from pathlib import Path
import json
import statistics as st
import sys

root = Path('/workspace')
here = root / 'research/kda_system/allocator_reuse_20261129'
candidate = Path(sys.argv[1])
default = root / 'research/kda_system/a3b_length_sweep_20261129/scale_audit_evidence/scale_audit_20261129T105435Z'
held = [root / ('research/kda_system/a3b_length_sweep_20261129/scale_audit_evidence/' + x) for x in ('scale_audit_20261129T104838Z','scale_audit_20261129T105137Z')]

def read_json(path): return json.loads(path.read_text())
def read_lines(path): return [json.loads(s) for s in path.read_text().splitlines() if s]
def median(xs): return st.median(xs)
def collect(run):
    status = read_json(run / 'status.json')
    rows = status['rows']
    layers = []
    pools = []
    for d in sorted(run.glob('load_*')):
        layers += read_lines(d / 'layer_trace.jsonl')
        if (d / 'pool_trace.jsonl').exists(): pools += read_lines(d / 'pool_trace.jsonl')
    return status, rows, layers, pools

cs, cr, cl, cp = collect(candidate)
ds, dr, dl, _ = collect(default)
hs = [collect(x)[0] for x in held]
assert cs['complete'] and ds['complete'] and all(x['complete'] for x in hs)
assert cs['loads'] == 2 and cs['reps'] == 2
assert set(cs['outputs_by_length']) == {'1024','2048','4096'}
for length, ids in cs['outputs_by_length'].items():
    assert ids == ds['outputs_by_length'][length]
    assert all(ids == x['outputs_by_length'][length] for x in hs)
assert cs['image_digest'] == ds['image_digest']
assert cs['model_revision'] == ds['model_revision']
assert cs['moe_binary_sha256'] == ds['moe_binary_sha256']
assert cs['kda_receipt'] == ds['kda_receipt']
assert cs['conv_receipt'] == ds['conv_receipt']

def measured(xs, length):
    return [x for x in xs if x['control']['phase'] == 'measurement' and x['control']['length'] == length]
def rows_at(xs, length): return [x for x in xs if x['length'] == length]
def aa(rows, key):
    pairs = {}
    for x in rows:
        pairs.setdefault((x['load'],x['rep'],x['length']),{})[x['slot']] = x[key]
    diffs = [abs(v['A1']-v['A2'])/((v['A1']+v['A2'])/2) for v in pairs.values() if set(v)=={'A1','A2'}]
    assert len(diffs)*2 == len(rows)
    return median(diffs)

summary = {'candidate': str(candidate.relative_to(root)), 'default': str(default.relative_to(root)),
           'image_digest': cs['image_digest'], 'model_revision': cs['model_revision'],
           'source_sha256': cs['source_sha256'], 'pool_binary_sha256': cs['pool_binary_sha256'],
           'outputs_by_length': cs['outputs_by_length'], 'lengths': {}, 'candidate_loads': cs['loads']}
for length in (1024,2048,4096):
    x = rows_at(cr,length); y=rows_at(dr,length)
    l = measured(cl,length); m=measured(dl,length); p=measured(cp,length)
    assert len(x)==8 and len(y)==4 and len(l)==8 and len(m)==4 and len(p)==8
    cb = median(z['layer_ns']['total']/1e6 for z in l)
    db = median(z['layer_ns']['total']/1e6 for z in m)
    cm = {'prefill-kernel': median(z['operator_phase_ms']['recurrence'] for z in l),
          'prefill-KDA-layer': cb, 'e2e-prefill': median(z['ttft_ms'] for z in x),
          'decode-kernel': None, 'decode-KDA-layer': None, 'e2e-decode': None,
          'e2e-total': median(z['e2e_ms'] for z in x)}
    dm = {'prefill-kernel': median(z['operator_phase_ms']['recurrence'] for z in m),
          'prefill-KDA-layer': db, 'e2e-prefill': median(z['ttft_ms'] for z in y),
          'decode-kernel': None, 'decode-KDA-layer': None, 'e2e-decode': None,
          'e2e-total': median(z['e2e_ms'] for z in y)}
    phases = {name: median(z['operator_phase_ms'][name] for z in l)
              for name in ('prepare','short_conv','gate_beta','recurrence','gated_norm')}
    attention = {name: median(z['attention_ns'][name]/1e6 for z in l)
                 for name in ('input_projection','metadata','operator_wall','output_projection','total')}
    layer = {name: median(z['layer_ns'][name]/1e6 for z in l)
             for name in ('attention_prepare','attention','attention_finish','ffn_prepare','moe','ffn_finish','total')}
    summary['lengths'][str(length)] = {
      'candidate_7_metrics_ms': cm, 'default_7_metrics_ms': dm,
      'descriptive_speedup': {name:(dm[name]/cm[name] if cm[name] else None) for name in cm},
      'candidate_aa_e2e_relative': aa(x,'e2e_ms'),
      'default_aa_e2e_relative': aa(y,'e2e_ms'),
      'candidate_operator_phases_ms': phases, 'candidate_attention_ms': attention,
      'candidate_layer_ms': layer,
      'candidate_layer_minor_faults': [z['scale_audit']['layer_minflt'] for z in l],
      'candidate_pool_miss_deltas': [z['pool_after']['misses']-z['pool_before']['misses'] for z in p],
      'candidate_pool_hit_deltas': [z['pool_after']['hits']-z['pool_before']['hits'] for z in p],
      'candidate_rss_kib': [z['rss_after_kib'] for z in p],
      'candidate_startup_reserved_bytes': sorted(set(z['startup_reservation_bytes'] for z in p)),
      'candidate_load_layer_medians_ms': {str(load):median(z['layer_ns']['total']/1e6 for z in l if z['control']['load']==load) for load in (0,1)},
    }
for load in (0,1):
    p = [x for x in cp if x['control']['load']==load]
    assert p[0]['control']['phase']=='startup'
    for length in (1024,2048,4096):
        w = [x for x in p if x['control']['phase']=='warmup' and x['control']['rep']==0 and x['control']['length']==length]
        assert len(w)==1
        summary.setdefault('first_warmup',{})[f'{load}:{length}'] = {
            'forward_minflt':w[0]['forward_minflt'],
            'pool_misses':w[0]['pool_after']['misses']-w[0]['pool_before']['misses'],
            'startup_reserved_bytes':w[0]['startup_reservation_bytes']}

out=here/'results/summary.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(summary,indent=2)+'\n')
print('SUMMARY',out)
for length,data in summary['lengths'].items():
 print(length, 'default_layer',round(data['default_7_metrics_ms']['prefill-KDA-layer'],2),
       'pool_layer',round(data['candidate_7_metrics_ms']['prefill-KDA-layer'],2),
       'default_e2e',round(data['default_7_metrics_ms']['e2e-total'],2),
       'pool_e2e',round(data['candidate_7_metrics_ms']['e2e-total'],2),
       'faults',data['candidate_layer_minor_faults'],
       'misses',data['candidate_pool_miss_deltas'])
