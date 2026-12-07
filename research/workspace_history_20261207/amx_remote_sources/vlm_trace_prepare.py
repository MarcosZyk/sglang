"""Generate and classify reproducible VLM workloads from pinned ServeGen data.

Uses the unchanged upstream workload generator. Fractions below describe this
seeded reconstruction, not original per-request production fractions.
"""
from pathlib import Path
import ast, collections, datetime, hashlib, json, os, sys
assert Path('/.dockerenv').exists()
ROOT = Path('/workspace'); REPORT = ROOT / 'reports/vlm_production_traces'
SRC = ROOT / '.cache/vlm_production_traces/ServeGen'
receipt = json.loads((REPORT / 'servegen_receipt.json').read_text()); assert receipt['complete']
# The upstream loader uses eval on dictionary strings. Check that every supplied
# value is a literal numeric dictionary before calling the unchanged loader.
support = collections.defaultdict(set)
for p in sorted((SRC / 'data/multimodal/mm-image').glob('*-dataset.json')):
    for fields in json.loads(p.read_text()).values():
        for field, value in fields.items():
            d = ast.literal_eval(value)
            assert isinstance(d, dict) and all(isinstance(k, int) and k >= 0 and isinstance(v, (int, float)) and v >= 0 for k, v in d.items())
            if d: assert abs(sum(d.values()) - 1) < 1e-5
            support[field].update(d)
sys.path.insert(0, str(SRC)); os.chdir(SRC)
import numpy as np
from servegen import Category, ClientPool
from servegen.construct import generate_workload
pool = ClientPool(Category.MULTIMODAL, 'mm-image')
windows = pool.span(0, 86400).get()
timestamps = sorted({w.timestamp for w in windows})
# 1 request/s is a diagnostic target rate. The upstream fitted client patterns
# are composed at this rate; it is not the service's original absolute QPS.
seed = 20261106
requests = generate_workload(pool, {ts: 1.0 for ts in timestamps}, duration=86400, seed=seed)
classes = collections.defaultdict(list); rows = []
for req in requests:
    data = {k: ([int(x) for x in v] if isinstance(v, list) else int(v)) for k, v in req.data.items()}
    text = data['text_tokens']; images = data['image_tokens']; image = sum(images); total = text + image
    if any(data.get(k, []) for k in ['audio_tokens', 'video_tokens']): raise AssertionError('Image/text only')
    rho = image / total if total else None
    if total == 0: category = 'empty'
    elif not images: category = 'text_only_control'
    elif rho <= .2: category = 'text_heavy'
    elif rho >= .8: category = 'image_heavy'
    else: category = 'mixed'
    row = dict(request_id=int(req.request_id), timestamp_s=float(req.timestamp), text_tokens=text,
               image_tokens=images, num_images=len(images), total_image_tokens=image,
               total_input_tokens=total, output_tokens=data['output_tokens'], image_fraction=rho,
               category=category, origin='ServeGen generated request; production-derived marginals and fitted arrivals')
    rows.append(row); classes[category].append(row)
assert all(classes[x] for x in ['text_heavy', 'image_heavy', 'mixed'])
manifest = REPORT / 'servegen_requests.jsonl'
with manifest.open('w') as f:
    for row in rows: f.write(json.dumps(row) + '\n')
stats = {}
for name, items in sorted(classes.items()):
    stats[name] = dict(count=len(items), fraction_of_generated_requests=len(items)/len(rows),
                      quantiles={field:dict(zip(['min','p50','p90','p99','max'], [float(x) for x in np.quantile([z[field] for z in items], [0,.5,.9,.99,1])]))
                                 for field in ['text_tokens','total_image_tokens','num_images','total_input_tokens','output_tokens']})
# Frozen, shape-stratified pilot: closest actual reconstructed request to each
# class's input-length p50/p90/p99. No latency-guided selection or padding.
pilot = []
for name in ['text_heavy', 'image_heavy', 'mixed']:
    items = sorted(classes[name], key=lambda x:(x['total_input_tokens'],x['request_id']))
    for label, q in [('p50',.5),('p90',.9),('p99',.99)]:
        target = float(np.quantile([x['total_input_tokens'] for x in items],q))
        row = min(items,key=lambda x:(abs(x['total_input_tokens']-target),x['request_id'])).copy()
        row.update(pilot_id=name+'_'+label, quantile=q, quantile_target_tokens=target)
        pilot.append(row)
summary = dict(complete=True, prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               source='https://github.com/alibaba/ServeGen', revision=receipt['revision'],
               production_model='Qwen2.5-VL-72B', model_evidence='ServeGen arXiv:2505.09999v3 Table 1',
               paper_years=[2025,2026], exact_production_collection_dates='Not specified in the inspected paper body; public timestamps are shifted',
               seed=seed, duration_s=86400, target_qps=1.0, generator='Unchanged pinned upstream generate_workload',
               request_count=len(rows), classes=stats, pilot_cases=pilot,
               public_support={k:dict(min=min(v),max=max(v)) for k,v in support.items() if v},
               source_clients=len(pool.clients), source_windows=len(timestamps),
               manifest_path=str(manifest.relative_to(ROOT)), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               limitations=['Generated requests are not raw original production invocations.',
                            'No image pixels, original text, original image sizes, raw session dependencies or observed GPU latencies.',
                            'Per-field marginals do not identify the original full joint distribution; use upstream sampling semantics and test sensitivity.',
                            'Source text support tops out at 4242 tokens; this release does not validate 128K/256K text context.',
                            'Image tokens refer to Qwen2.5-VL; a different processor must recompute token counts from pixels for faithful model-specific replay.',
                            'Qwen2.5-VL uses softmax attention, not KDA. Replaying these workload geometries on KDA does not accelerate the original Qwen model.'])
(REPORT / 'servegen_workload_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
(REPORT / 'pilot_cases.json').write_text(json.dumps(dict(complete=True, frozen_before_timings=True, rows=pilot), indent=2)+'\n')
print('WORKLOAD PREPARED',json.dumps({k:summary[k] for k in ['revision','request_count','source_clients','classes','pilot_cases']},indent=2),flush=True)
